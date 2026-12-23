"""
Open-source simulator sim-to-sim benchmark using NREL's ALTRIOS 1.1.0 (https://github.com/NatLabRockies/altrios,
BSD-3-Clause) on its real Minnesota Taconite corridor (US_Taconite, 55 km with grades, curves, and 24 km/h
speed restriction zones) and measured Minnesota weather.

Two levels of independent open-source simulator validation are performed in one run (zero retraining of ELECT
or any learned baseline):

  1. Closed-Loop Sim-to-Sim Plant Transfer (`AltrioPlantPhysics`):
     Only the *true plant* (`env.true_physics`) is replaced by NREL ALTRIOS's independent train physics model
     while every controller's internal model (`env.physics`, MPC, emulator, eco governor, shields) remains
     unchanged:
       - Distributed-mass 80 m train (`TrainRes::Strap` averaging of grade and curve forces over [x - 80, x]
         instead of point-mass evaluation at the train head);
       - ALTRIOS RailVehicle resistance law: static axle bearing drag (40.26 N/axle x 16 axles),
         mass-proportional rolling resistance (rolling_ratio = 0.001546 * M * g), and ALTRIOS aerodynamic
         drag (0.5 * rho_0 * CdA_total * v^2, CdA_total = 16.35 m^2 for 4 cars) — structurally distinct from
         ELECT's fixed Davis A*v^2 + B*v + C model;
       - ALTRIOS rotational inertia (750 kg/axle x 16 axles = 12,000 kg -> ~12-14% vs ELECT's nominal 8%);
       - ALTRIOS ElectricDrivetrain power-hyperbola traction limit (min(F_max, eta * P_max / v) with
         eta = 0.92, P_max = 1.8 MW) instead of ELECT's 14 m/s knee.

  2. Independent Compiled-Rust `altrios.SetSpeedTrainSim.walk()` Powertrain Audit:
     Selected closed-loop trajectories (ELECT variants + top baselines) are replayed directly through
     unmodified compiled-Rust `altrios.SetSpeedTrainSim.walk()` (BatteryElectricLoco + Kokam NMC battery +
     ElectricDrivetrain + Strap resistance on Taconite-NoBalloon.yaml) to independently verify wheel traction
     energy, net battery/electrical energy (with real regen & drivetrain losses), peak power, and feasibility.

Usage (from deadline_station_trackGen/):
    python real_lines/altrios_lines.py --install
    python real_lines/altrios_sim_benchmark.py --check
    python real_lines/altrios_sim_benchmark.py
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
ROOT = PROJ.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(ROOT / "core"))

import altrios_lines as al                 # noqa: E402
import real_lines as rl                    # noqa: E402
import vaquero_line as vq                  # noqa: E402
import vaquero_track_benchmark as vtb      # noqa: E402
from havaei_generalizing_rl import NonlinearTrainPhysics  # noqa: E402


# =====================================================================================================
# 1. NREL ALTRIOS Plant Physics (replaces ONLY env.true_physics; controllers keep their nominal model)
# =====================================================================================================
class AltrioPlantPhysics(vq.RealTrackPhysics):
    """True plant governed by NREL ALTRIOS 1.1.0 RailVehicle + Strap + ElectricDrivetrain physics."""

    # Parameters directly from ALTRIOS 1.1.0 Manifest_Loaded.yaml (4-car scaled EMU consist)
    N_AXLES_PER_CAR = 4
    BEARING_RES_PER_AXLE_N = 40.26
    ROLLING_RATIO = 0.001546
    CDA_PER_CAR_M2 = 4.087
    MASS_ROT_PER_AXLE_KG = 750.0
    RHO0_AIR = 1.225
    TRAIN_LENGTH_4CAR_M = 80.0
    EDRV_ETA = 0.92
    EDRV_PMAX_4CAR_W = 1.85e6

    def init_altrios_params(self) -> None:
        n_cars = max(1.0, 4.0 * float(self.car_scale))
        n_axles = self.N_AXLES_PER_CAR * n_cars
        self.length_m = self.TRAIN_LENGTH_4CAR_M * float(self.car_scale)
        self.mass_rot_kg = self.MASS_ROT_PER_AXLE_KG * n_axles
        self.M_eff = self.M + self.mass_rot_kg
        self._bearing_N = self.BEARING_RES_PER_AXLE_N * n_axles
        self._rolling_N = self.ROLLING_RATIO * self.M * self.g
        self._aero_k = 0.5 * self.RHO0_AIR * (self.CDA_PER_CAR_M2 * n_cars)
        self._pmax_W = self.EDRV_PMAX_4CAR_W * float(self.car_scale)

    def basic_resistance(self, v: float) -> float:
        if v <= 1e-4:
            return 0.0
        # ALTRIOS: bearing + mass-proportional rolling + aerodynamic (no linear Davis B term)
        return self._bearing_N + self._rolling_N + self._aero_k * (v * v)

    def max_propulsion_force(self, v: float, u_cmd: float) -> float:
        if u_cmd >= 0.0:
            f_adh = self.M_eff * self.max_traction_accel
            if v > 1.0:
                f_pwr = (self.EDRV_ETA * self._pmax_W) / v
                return min(f_adh, f_pwr)
            return f_adh
        return self.M_eff * self.max_braking_decel


def install_altrios_plant_hook(env_cls) -> None:
    """Wraps env._sync_physics_and_mpc so:
      - env.physics (controller's internal model) uses the real track with nominal NonlinearTrainPhysics;
      - env.true_physics (the simulated world) uses AltrioPlantPhysics (distributed 80 m Strap + ALTRIOS
        resistance/inertia/drivetrain), creating a genuine sim-to-sim plant mismatch with zero retraining.
    """
    if getattr(env_cls, "_altrios_plant_hooked", False):
        return
    orig = env_cls._sync_physics_and_mpc

    def _sync_with_altrios(self, *a, **kw):
        orig(self, *a, **kw)
        # Controller model: standard RealTrackPhysics (point-mass Davis model, unchanged)
        vq.attach_real_track(self.physics, self.corridor)
        # True plant: NREL ALTRIOS distributed-mass + RailVehicle resistance + ElectricDrivetrain physics
        pk0 = getattr(self.corridor, "real_track_pk0", None)
        if pk0 is not None:
            self.true_physics.__class__ = AltrioPlantPhysics
            self.true_physics.track = vq.get_line(getattr(self.corridor, "real_track_service", "nonstop"))
            self.true_physics.track_pk0 = float(pk0)
            self.true_physics.init_altrios_params()

    env_cls._sync_physics_and_mpc = _sync_with_altrios
    env_cls._altrios_plant_hooked = True


# =====================================================================================================
# 2. Independent Compiled-Rust `altrios.SetSpeedTrainSim.walk()` Audit
# =====================================================================================================
def wrap_evaluator_for_rust_audit(drm, traces_sink: list[dict], max_ep_audit: int = 10) -> None:
    """Wraps drm.evaluate_multi_station_journey to capture exact 0.5 s (t, v, mass_kg) traces for the first
    `max_ep_audit` journeys per method (all 20 methods) without altering dynamic_railroad_mpc.py."""
    orig = drm.evaluate_multi_station_journey
    seen_per_label: dict[str, int] = {}

    def _wrapped(label, scenario, *a, **kw):
        ep_n = seen_per_label.get(label, 0)
        seen_per_label[label] = ep_n + 1
        want = ep_n < max_ep_audit
        if want:
            kw["record_traj"] = True
        res = orig(label, scenario, *a, **kw)
        if want and isinstance(res, dict) and res.get("traj"):
            tr = res["traj"]
            t_arr = np.asarray(tr["t"], dtype=float)
            v_arr = np.maximum(0.0, np.asarray(tr["v"], dtype=float))
            mass_kg = float(np.mean([float(l.get("mass_kg", 85000.0)) for l in scenario.get("legs", [])] or [85000.0]))
            if t_arr.size >= 4:
                t0 = float(t_arr[0])
                traces_sink.append(dict(
                    method=str(label),
                    ep=ep_n,
                    mass_kg=mass_kg,
                    t=[round(float(ti - t0), 3) for ti in t_arr],
                    v=[round(float(vi), 4) for vi in v_arr],
                ))
        return res

    drm.evaluate_multi_station_journey = _wrapped


def replay_traces_in_rust_altrios(traces_path: Path, out_csv: Path) -> None:
    """Feeds recorded closed-loop speed traces straight into compiled-Rust `altrios.SetSpeedTrainSim.walk()`."""
    worker = r"""
import json, sys, csv
from collections import defaultdict
import numpy as np
import altrios as alt

traces_path, out_csv = sys.argv[1], sys.argv[2]
data = json.load(open(traces_path))

network = alt.Network.from_file(alt.resources_root() / "networks/Taconite-NoBalloon.yaml")
link_path = alt.LinkPath.from_csv_file(alt.resources_root() / "demo_data/link_path.csv")
rail_v = alt.RailVehicle.from_file(alt.resources_root() / "rolling_stock/Manifest_Loaded.yaml")
edrv = alt.ElectricDrivetrain(pwr_out_frac_interp=[0.0, 1.0], eta_interp=[0.92, 0.92],
                              pwr_out_max_watts=1.85e6, save_interval=1)
res = alt.ReversibleEnergyStorage.from_file(
    alt.resources_root() / "powertrains/reversible_energy_storages/Kokam_NMC_75Ah_flx_drive.yaml")

rows = []
for rec in data:
    t = rec["t"]
    v = [max(0.0, float(x)) for x in rec["v"]]
    if len(t) < 4 or max(v) < 0.2:
        continue
    mass_kg = float(rec["mass_kg"])
    # Ensure strictly increasing time (multi-leg traces jump across station dwell)
    tt, vv = [0.0], [v[0]]
    t_acc = 0.0
    for k in range(1, len(t)):
        dt = float(t[k] - t[k - 1])
        if dt <= 1e-6:
            continue
        if dt > 2.0:
            # station dwell gap: hold 0 m/s for 0.5 s then resume
            t_acc += 0.5
            tt.append(t_acc); vv.append(0.0)
            t_acc += 0.5
            tt.append(t_acc); vv.append(v[k])
        else:
            t_acc += dt
            tt.append(t_acc); vv.append(v[k])
    if len(tt) < 4:
        continue
    bel = alt.Locomotive.from_pydict({
        "loco_type": {"BatteryElectricLoco": {"res": res.to_pydict(), "edrv": edrv.to_pydict()}},
        "pwr_aux_offset_watts": 8.55e3, "pwr_aux_traction_coeff": 540e-6,
        "force_max_newtons": 170e3, "mass_kilograms": 15000.0, "save_interval": 1,
    })
    tc = alt.TrainConfig(rail_vehicles=[rail_v], n_cars_by_type={"Manifest_Loaded": 4},
                         train_length_meters=80.0, train_mass_kilograms=max(10000.0, mass_kg - 15000.0))
    tsb = alt.TrainSimBuilder(train_id="emu", train_config=tc, loco_con=alt.Consist([bel], 1))
    st = alt.SpeedTrace(time_seconds=tt, speed_meters_per_second=vv)
    try:
        sim = tsb.make_set_speed_train_sim(network=network, link_path=link_path, speed_trace=st, save_interval=1)
        sim.walk()
        df = sim.to_dataframe()
        dist_km = max(1e-6, float(df["history.total_dist_meters"][-1]) / 1000.0)
        mass_t = float(df["history.mass_static_kilograms"][-1]) / 1000.0
        e_whl_pos_wh = float(df["history.energy_whl_out_pos_joules"][-1]) / 3600.0
        e_whl_neg_wh = float(df["history.energy_whl_out_neg_joules"][-1]) / 3600.0
        e_elec_wh = float(df["loco_con.loco_vec.[0].loco_type.BatteryElectricLoco.res.history.energy_out_electrical_joules"][-1]) / 3600.0
        peak_kw = float(np.max(df["history.pwr_whl_out_watts"].to_numpy())) / 1000.0
        rows.append(dict(
            method=rec["method"], ep=rec["ep"], ok=1,
            dist_km=dist_km, mass_t=mass_t,
            whl_pos_wh_tkm=e_whl_pos_wh / (mass_t * dist_km),
            whl_net_wh_tkm=(e_whl_pos_wh - e_whl_neg_wh) / (mass_t * dist_km),
            elec_net_wh_tkm=e_elec_wh / (mass_t * dist_km),
            peak_pwr_kw=peak_kw,
        ))
    except Exception:
        rows.append(dict(method=rec["method"], ep=rec["ep"], ok=0,
                         dist_km=0.0, mass_t=mass_kg/1000.0,
                         whl_pos_wh_tkm=float("nan"), whl_net_wh_tkm=float("nan"),
                         elec_net_wh_tkm=float("nan"), peak_pwr_kw=float("nan")))

with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["method","ep","ok","dist_km","mass_t",
                                      "whl_pos_wh_tkm","whl_net_wh_tkm","elec_net_wh_tkm","peak_pwr_kw"])
    w.writeheader()
    w.writerows(rows)

by_m = defaultdict(list)
for r in rows:
    by_m[r["method"]].append(r)
print("\n=== NREL ALTRIOS 1.1.0 Compiled-Rust SetSpeedTrainSim Independent Audit ===", flush=True)
print(f"{'Method':<42s} {'OK':>5s} {'WhlPos Wh/tkm':>14s} {'ElecNet Wh/tkm':>15s} {'Peak kW':>9s}", flush=True)
for m, rs in by_m.items():
    ok = sum(r["ok"] for r in rs)
    vp = [r["whl_pos_wh_tkm"] for r in rs if r["ok"]]
    ve = [r["elec_net_wh_tkm"] for r in rs if r["ok"]]
    pk = [r["peak_pwr_kw"] for r in rs if r["ok"]]
    print(f"{m:<42s} {ok:>2d}/{len(rs):<2d} {np.mean(vp) if vp else float('nan'):>14.2f} "
          f"{np.mean(ve) if ve else float('nan'):>15.2f} {np.mean(pk) if pk else float('nan'):>9.1f}", flush=True)
"""
    subprocess.run([str(al.ALTRIOS_PY), "-c", worker, str(traces_path), str(out_csv)], check=True)


def main() -> None:
    argv = sys.argv[1:]
    check_only = vtb._pop_flag(argv, "--check")
    plant_mode = vtb._pop_opt(argv, "--plant", "altrios")     # "altrios" (sim-to-sim) or "nominal"
    audit_eps = int(vtb._pop_opt(argv, "--audit-eps", "10"))
    z_sigma_str = vtb._pop_opt(argv, "--z-sigma", "")
    v_cap = float(vtb._pop_opt(argv, "--v-cap", str(rl.vq.DEFAULT_V_CAP_MPS)))
    if "--real-data" in argv:
        sys.exit("--real-data selects the Digitraffic suite; the ALTRIOS suite runs on US_Taconite.")
    z_tag = f"_z{z_sigma_str.replace('.', 'p')}" if z_sigma_str else ""
    tag = f"US_Taconite_{plant_mode}{z_tag}"
    out = PROJ / "data_real_lines" / tag
    vtb.DEFAULT_ARGS.update({
        "--data-dir": str(out),
        "--plot": str(out / f"{tag}_rl_cosine_mpc.png"),
        "--dual-plot": str(out / f"{tag}_wind_trajectory_shield_dual_axis.png"),
    })
    argv = vtb._with_defaults(argv)
    problems = [p for p in vtb.preflight(argv) if not p.startswith("dataset missing")]
    if not al.npz_path().exists():
        problems.append("dataset missing: run `python real_lines/altrios_lines.py --install`")
    for p in problems:
        print(f"[altrios_sim] {p}")
    if check_only:
        if al.npz_path().exists():
            al.summary(int(argv[argv.index("--eval-runs") + 1]), int(argv[argv.index("--n-legs") + 1]), v_cap)
        print(f"[altrios_sim] plant={plant_mode} z_sigma={z_sigma_str or 'default'} | check done (no simulation run).",
              "Problems above." if problems else "Ready to run.")
        sys.exit(1 if problems else 0)
    if problems:
        sys.exit("[altrios_sim] refusing to run; fix the problems above.")

    data_dir = Path(argv[argv.index("--data-dir") + 1])
    data_dir.mkdir(parents=True, exist_ok=True)
    import dynamic_railroad_mpc as drm
    if z_sigma_str:
        z_val = float(z_sigma_str)
        import goodall_trajectory_shield as gts
        import safety_shield as ss
        for cls in (gts.TrajectoryShieldConfig, ss.ShieldConfig):
            orig_init = cls.__init__
            def _make_init(_orig, _z):
                def _wrapped_init(self, *a, **kw):
                    _orig(self, *a, **kw)
                    if "z_sigma" not in kw:
                        self.z_sigma = _z
                return _wrapped_init
            cls.__init__ = _make_init(orig_init, z_val)
            cls.z_sigma = z_val
        assert abs(gts.TrajectoryShieldConfig().z_sigma - z_val) < 1e-9
        assert abs(ss.ShieldConfig().z_sigma - z_val) < 1e-9
        print(f"[altrios_sim] override shield z_sigma = {z_val:.4f} (verified)", flush=True)
    line = al.use_line()
    if plant_mode == "altrios":
        install_altrios_plant_hook(drm.MPCTransitionRailroadEnv)
    else:
        rl.vq.install_env_hook(drm.MPCTransitionRailroadEnv)
    traces_sink: list[dict] = []
    if audit_eps > 0:
        wrap_evaluator_for_rust_audit(drm, traces_sink, max_ep_audit=audit_eps)
    drm.generate_multi_station_scenario = rl.make_scenario_generator(drm.generate_multi_station_scenario, line, v_cap=v_cap)
    print(f"[altrios_sim] corridor {al.LINE_ID}: {line.source} | plant={plant_mode} | speed cap {v_cap} m/s", flush=True)
    sys.argv = [str(PROJ / "dynamic_railroad_mpc.py")] + argv
    drm.main()
    if traces_sink:
        traces_path = data_dir / "altrios_recorded_traces.json"
        traces_path.write_text(json.dumps(traces_sink))
        replay_traces_in_rust_altrios(traces_path, data_dir / "altrios_rust_audit.csv")


if __name__ == "__main__":
    main()
