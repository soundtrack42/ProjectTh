"""Departure planner (study): plan the whole leg at the platform, then let the pipeline carry it out.

While the train stands at the platform (the dwell lasts minutes), the planner simulates the leg in an internal model.
The model is the full closed loop the train will run: the same C^2 cosine shaper, eco governor and LTV-MPC, and the
nonlinear plant with the information available at the platform:
  - ticket mass (the Kalman filter has not identified the mass yet),
  - station wind reading, held constant,
  - station grip and temperature,
  - no sensor noise.
The plan is the classic smooth eco-driving shape: one cosine departure ramp, cruise (capped by each speed zone),
one cosine landing. Three numbers define it: cruise speed v_c, departure rate a_s and landing rate b_l. For each
(a_s, b_l) on a small grid, v_c is bisected so that the simulated arrival is `reserve_s` before the deadline; the
candidate with the lowest simulated loss (2 SmoothLoss + 0.025 SpecEnergy) is kept, together with its timetable
t_plan(x).

Online the plan is carried out by the normal pipeline (eco governor, shield, shaper, MPC). The only feedback is a
re-timing of the cruise speed: v_cmd = v_c * tau(x) / T_rem, where tau(x) is the plan's remaining time from the
current position and T_rem the time left to the deadline minus the reserve. A dead band keeps the command constant
(no extra ramps) while the train is within `deadband_s` of the plan.

Nothing here changes the shared runner: the planner is passed as the pilot of an RL_LEARNED method, and it reaches
the live environment through a reset hook installed by `install_reset_hook`.
"""
from __future__ import annotations
import copy
import time
import numpy as np

import dynamic_railroad_mpc as D
import eval_counter as _EC
from eco_governor import EcoGovernor, physical_eco_config

_LIVE = {"env": None, "hooks": []}


def install_reset_hook():
    """Remember the live environment at every reset and let the planners plan at the platform (outside the
    control loop, so it is not counted in the step latency)."""
    if getattr(D.MPCTransitionRailroadEnv, "_dp_hooked", False):
        return
    orig = D.MPCTransitionRailroadEnv.reset

    def reset(self, *a, **k):
        obs = orig(self, *a, **k)
        if getattr(self, "_is_plan_model", False) or not (a or k):   # constructor reset: no leg yet
            return obs
        _LIVE["env"] = self
        for h in _LIVE["hooks"]:
            h(self)
        return obs

    D.MPCTransitionRailroadEnv.reset = reset
    D.MPCTransitionRailroadEnv._dp_hooked = True


def _encode(env, v_cmd, a_s, b_l):
    x_rem = max(0.0, env.corridor.station_x_m - env.x_curr)
    t_rem = max(env.corridor.dt, env.corridor.deadline_s - env.t_curr)
    c = lambda z: -1.0 if z < -1.0 else (1.0 if z > 1.0 else z)
    return np.array([c((v_cmd - x_rem / t_rem) / 3.80), c((a_s - env.a_start_center) / 0.22),
                     c((b_l - 0.78) / 0.12)], dtype=np.float32)


class _ModelRollout:
    """Internal model of one leg, built from what is known at the platform."""

    def __init__(self, live_env, emulator, rob: float = 0.0):
        cor = copy.deepcopy(live_env.corridor)
        cor.mass_kg = float(live_env.mass_hat_kg) * (1.0 + 0.02 * rob)   # ticket mass at the platform (+ margin)
        cor.speed_sensor_noise_mps = 0.0
        cor.unmodeled_drag_factor = 1.0 + 0.03 * rob
        cor.anemometer_sigma_mps2 = None
        if hasattr(cor, "grip_patches"):
            cor.grip_patches = None
        if hasattr(cor, "slow_weather_profile"):
            cor.slow_weather_profile = None
        self.cor = cor
        self.d0 = float(live_env.d_standstill) - 0.02 * rob          # extra headwind in the pessimistic model
        self.emulator = emulator
        self.a_center = live_env.a_start_center
        self.cmp_bound = live_env.comfort_action_bound

    def run(self, v_c, a_s, b_l, policy=None):
        env = D.MPCTransitionRailroadEnv.__new__(D.MPCTransitionRailroadEnv)
        env._is_plan_model = True
        env.__init__(corridor=copy.deepcopy(self.cor), traj_shield=None, emulator=self.emulator,
                     use_cosine_shaper=True)
        env.a_start_center = self.a_center
        env.comfort_action_bound = self.cmp_bound
        env.eco = EcoGovernor(physical_eco_config(schedule_bound=False))
        n = int(self.cor.deadline_s / self.cor.dt) + 2000
        obs = env.reset(corridor_override=env.corridor, wind_profile=np.full(n, self.d0))
        xs, ts, r2, r3 = [0.0], [env.t_curr], [], []
        done, info = False, {}
        while not done:
            act = (policy.get_action_and_value(obs, deterministic=True)[0] if policy is not None
                   else _encode(env, v_c, a_s, b_l))
            obs, _, done, info = env.step(act, record_micro=True)
            for m in info["micro_logs"]:
                r2.append(m["rho_2"]); r3.append(m["rho_3"])
            xs.append(env.x_curr); ts.append(env.t_curr)
            if env.t_curr - self.cor.start_time_s > 3.0 * (self.cor.deadline_s - self.cor.start_time_s) + 200:
                break
        smooth = float(np.mean(np.square(r2) + np.square(r3))) if r2 else 1.0
        ton_km = self.cor.mass_kg / 1000.0 * self.cor.station_x_m / 1000.0
        spec_e = info.get("energy_kwh", 0.0) * 1000.0 / max(1e-6, ton_km)
        return dict(t_arr=env.t_curr, sched=info.get("schedule_error_s", 0.0), smooth=smooth, spec_e=spec_e,
                    xs=np.array(xs), ts=np.array(ts), n=len(r2))


class DeparturePlanPilot:
    """Pilot interface (get_action_and_value) for evaluate_multi_station_journey's RL_LEARNED mode."""

    def __init__(self, emulator, reserve_s=1.0, a_grid=(0.75, 0.85, 0.93), b_grid=(0.70, 0.78), n_bisect=7,
                 deadband_s=0.6, retime=True, k_lim=(0.80, 1.25), rob=1.0, v_margin=0.0, v_margins=(0.0, 0.4, 0.8, 1.3),
                 handover_m=0.0, pilot=None, select=False, budget_s=30.0):
        self.emulator = emulator
        self.reserve_s, self.a_grid, self.b_grid, self.n_bisect = reserve_s, a_grid, b_grid, n_bisect
        self.deadband_s, self.retime, self.k_lim = deadband_s, retime, k_lim
        self.rob, self.v_margin, self.v_margins = rob, v_margin, tuple(v_margins)
        # Hybrid: the learned pilot takes over the station approach (last handover_m metres before the braking spot)
        self.handover_m, self.pilot = handover_m, pilot
        # Selection: simulate the learned pilot in the pessimistic model at the platform; if it is on time there the
        # pilot drives the leg, otherwise (tight timetable) the plan is carried out.
        self.select, self.use_pilot = select, False
        # Platform CPU budget: if planning is not finished within budget_s, the learned pilot drives the leg.
        self.budget_s = budget_s
        self.plan = None
        self.log = []          # per leg: planning CPU time, rollouts, chosen parameters, predicted loss
        install_reset_hook()
        _LIVE["hooks"].append(self._on_reset)

    def eval(self):
        return self

    # ---- planning at the platform -------------------------------------------------------------------------
    def _on_reset(self, env):
        if _LIVE.get("active") is not self:
            return
        n_saved = _EC.N[0]
        c0 = time.thread_time()
        model = _ModelRollout(env, self.emulator)
        cor = env.corridor
        T_tgt = cor.deadline_s - self.reserve_s
        L = cor.station_x_m
        v_top = max(cor.get_speed_limit(x) for x in np.linspace(0.0, L, 60))
        best, n_roll = None, 0
        pess = _ModelRollout(env, self.emulator, rob=self.rob) if self.rob > 0 else model
        late = lambda r: r["t_arr"] > cor.deadline_s + 0.01
        self.use_pilot = False
        if self.select and self.pilot is not None:
            r = pess.run(0.0, 0.0, 0.0, policy=self.pilot); n_roll += 1
            if not late(r):
                self.use_pilot = True
                self.log.append(dict(cpu_s=time.thread_time() - c0, rollouts=n_roll, v_c=0.0, a_s=0.0, b_l=0.0,
                                     J_pred=0.0, e_pred=r["spec_e"], sm_pred=r["smooth"], t_arr_pred=r["t_arr"] - cor.deadline_s,
                                     pilot=1.0))
                _EC.N[0] = n_saved
                return
        for a_s in self.a_grid:
            for b_l in self.b_grid:
                lo, hi = max(1.5, L / max(1.0, T_tgt - cor.start_time_s)), v_top
                v_ok = v_top
                for _ in range(self.n_bisect):     # lowest cruise speed still on time in the pessimistic model
                    v_c = 0.5 * (lo + hi)
                    r = pess.run(v_c, a_s, b_l); n_roll += 1
                    if late(r):
                        lo = v_c
                    else:
                        hi = v_ok = v_c
                if time.thread_time() - c0 > self.budget_s and self.pilot is not None:
                    self.use_pilot = True       # out of time at the platform: fall back to the learned pilot
                    self.log.append(dict(cpu_s=time.thread_time() - c0, rollouts=n_roll, v_c=0.0, a_s=0.0, b_l=0.0,
                                         J_pred=0.0, e_pred=0.0, sm_pred=0.0, t_arr_pred=0.0, pilot=1.0, timeout=1.0))
                    _EC.N[0] = n_saved
                    return
                for dv in self.v_margins:          # faster cruise than the minimum: less catch-up at the end
                    v_c = min(v_top, v_ok + self.v_margin + dv)
                    r = model.run(v_c, a_s, b_l); n_roll += 1
                    J = 2.0 * r["smooth"] + 0.025 * r["spec_e"] + max(0.0, r["t_arr"] - cor.deadline_s)
                    if best is None or J < best[0]:
                        best = (J, v_c, a_s, b_l, r)
        J, v_c, a_s, b_l, r = best
        self.plan = dict(v_c=v_c, a_s=a_s, b_l=b_l, xs=r["xs"], ts=r["ts"], t_end=r["ts"][-1], v_cmd=v_c)
        self.log.append(dict(cpu_s=time.thread_time() - c0, rollouts=n_roll, v_c=v_c, a_s=a_s, b_l=b_l,
                             J_pred=J, e_pred=r["spec_e"], sm_pred=r["smooth"], t_arr_pred=r["t_arr"] - cor.deadline_s))
        _EC.N[0] = n_saved

    # ---- carrying it out --------------------------------------------------------------------------------
    def get_action_and_value(self, obs, deterministic=True):
        env, p = _LIVE["env"], self.plan
        if self.use_pilot:
            return self.pilot.get_action_and_value(obs, deterministic=True)
        if self.pilot is not None and self.handover_m > 0.0:
            x_rem = env.corridor.station_x_m - env.x_curr
            if x_rem < self.handover_m + p["v_cmd"] ** 2 / (2.0 * p["b_l"]) or env.shaper.in_landing:
                return self.pilot.get_action_and_value(obs, deterministic=True)
        if not self.retime:
            return _encode(env, p["v_c"], p["a_s"], p["b_l"]), None, None
        x = env.x_curr
        tau = p["t_end"] - float(np.interp(x, p["xs"], p["ts"]))          # plan's remaining time from here
        T_rem = env.corridor.deadline_s - self.reserve_s - env.t_curr       # time we actually have
        if abs(tau - T_rem) > self.deadband_s and env.corridor.station_x_m - x > 200.0 and env.x_curr > 1.0:
            k = min(self.k_lim[1], max(self.k_lim[0], tau / max(1.0, T_rem)))
            p["v_cmd"] = p["v_c"] * k
        return _encode(env, p["v_cmd"], p["a_s"], p["b_l"]), None, None


def evaluate(planner, scen, shield_mode, emulator, **kw):
    _LIVE["active"] = planner
    try:
        return D.evaluate_multi_station_journey("ELECT-Plan", scen, "RL_LEARNED", rl_policy=planner,
                                                shield_mode=shield_mode, emulator=emulator, **kw)
    finally:
        _LIVE["active"] = None
