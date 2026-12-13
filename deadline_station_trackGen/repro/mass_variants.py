"""
Departure mass identification: anemometer-noise variants (tab:anem_noise) and second-anemometer position sweep
(tab:anem_pos), on the journeys of benchmark_mass_id.py (departure only, nominal pilot command).

  noise "none"   : noise-free anemometer readings
  noise "lowcost": low-cost ultrasonic sensor (default, per-step sigma from the scenario)
  noise "stress" : constant 0.008 / 0.018 m/s^2 (nominal / extreme legs)

    python repro/mass_variants.py OUT.json
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
PROJ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJ))
os.chdir(PROJ)

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)
import benchmark_mass_id as B  # noqa: E402
import dynamic_railroad_mpc as D  # noqa: E402


def with_noise(leg, kind):
    leg = dict(leg)
    cor = copy.deepcopy(leg["corridor"])
    if kind == "none":
        n = len(np.atleast_1d(cor.anemometer_sigma_mps2)) if cor.anemometer_sigma_mps2 is not None else len(leg["wind_profile"])
        cor.anemometer_sigma_mps2 = np.zeros(n)
    elif kind == "stress":
        cor.anemometer_sigma_mps2 = None   # legacy constant noise 0.008 / 0.018 m/s^2
    leg["corridor"] = cor
    return leg


def mae(rows, noisy):
    sel = [r for r in rows if r["noisy"] == noisy]
    return float(np.mean([abs(r["est"] - r["true"]) for r in sel])), float(max(abs(r["est"] - r["true"]) for r in sel)), len(sel)


def main():
    out = sys.argv[1]
    emu = D.LearnedLinearizationModel(hidden_dim=64)
    emu.load_state_dict(torch.load("checkpoints/best_emulator.pt", map_location="cpu"))
    emu.eval()
    historic = {int(h["ep"]): h for h in json.load(open("historic_extreme_suite.json"))}
    res = {"noise": {}, "position": {}}
    for suite in ("real", "synthetic"):
        legs = [leg for sc in B.build_scenarios(suite, "2026-11-16", 8311, historic if suite == "real" else None)
                for leg in sc["legs"]]
        for kind in ("none", "lowcost", "stress"):
            for xa2 in (0.0, 10.0):
                rows = [B.identify_departure_mass(emu, with_noise(l, kind), xa2) for l in legs]
                res["noise"][f"{suite}_{kind}_{xa2:g}"] = {"nominal": mae(rows, False), "extreme": mae(rows, True)}
                print(suite, kind, xa2, res["noise"][f"{suite}_{kind}_{xa2:g}"], flush=True)
        if suite == "synthetic":
            for xa2 in (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 15.0):
                rows = [B.identify_departure_mass(emu, l, xa2) for l in legs]
                res["position"][f"{xa2:g}"] = {"nominal": mae(rows, False), "extreme": mae(rows, True)}
                print("pos", xa2, res["position"][f"{xa2:g}"], flush=True)
    # Streaming the wind (tuning journeys, seeds 5000 + 29k): one reading at standstill, station anemometer
    # streamed (station-only window), both anemometers streamed (second at 10 m).
    from railroad_corridor import generate_multi_station_scenario
    tune = [leg for ep in range(30) for leg in generate_multi_station_scenario(
        seed=5000 + 29 * ep, n_legs=0, wind_mode="mixed", allow_infeasible_breaks=(ep > 0),
        extreme_noise=(ep % 2 == 1))["legs"]]
    orig = D.MPCTransitionRailroadEnv._mkf_wind_reading

    def once(self, z):   # the standstill reading already seeds the filter (_mkf_init): no further readings
        return None

    res["stream"] = {}
    for name, xa2, patch in (("once", 0.0, True), ("station", 0.0, False), ("second", 10.0, False)):
        D.MPCTransitionRailroadEnv._mkf_wind_reading = once if patch else orig
        rows = [B.identify_departure_mass(emu, l, xa2) for l in tune]
        res["stream"][name] = {"nominal": mae(rows, False), "extreme": mae(rows, True)}
        print("stream", name, res["stream"][name], flush=True)
    D.MPCTransitionRailroadEnv._mkf_wind_reading = orig
    D.STATION_ANEMOMETER2_X_M = 10.0
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
