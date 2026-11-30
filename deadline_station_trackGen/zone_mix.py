"""Training-data mix: each leg keeps the usual 5-zone layout with p=0.75; with p=0.25 it gets 1 long zone (60%)
or 2 long zones (40%, cut at 30-70% of the leg), limits in [12.5, 17.8] m/s. Deadlines shift by the change in
minimum running time, so each leg keeps its schedule slack. Training and validation journeys only."""
from __future__ import annotations
import copy, math
import numpy as np
from railroad_corridor import SpeedLimitZone
from havaei_generalizing_rl import NonlinearTrainPhysics

P_SIMPLE = 0.25


def min_running_time_s(corridor, physics: NonlinearTrainPhysics, a_acc: float = 0.96, b_dec: float = 0.78,
                       dx: float = 2.0) -> float:
    """Point-mass minimum running time over the leg: accelerate at min(a_acc, traction) against Davis,
    grade and curve forces, respect the zone limits, brake at b_dec into lower limits and the stop."""
    L = float(corridor.station_x_m)
    n = int(math.ceil(L / dx)) + 1
    xs = np.linspace(0.0, L, n)
    h = xs[1] - xs[0]
    ceil = np.array([corridor.get_speed_limit(x) for x in xs])
    ceil[-1] = 0.0
    for i in range(n - 2, -1, -1):                                       # braking envelope
        ceil[i] = min(ceil[i], math.sqrt(ceil[i + 1] ** 2 + 2.0 * b_dec * h))
    v = np.zeros(n)
    m_eff = physics.M_eff
    for i in range(n - 1):                                               # traction envelope
        vi = v[i]
        f_res = physics.basic_resistance(vi) + physics.grade_resistance(xs[i]) + physics.curve_resistance(xs[i])
        a = min(a_acc, physics.max_propulsion_force(vi, 1.0) / m_eff) - f_res / m_eff
        v[i + 1] = min(ceil[i + 1], math.sqrt(max(0.0, vi * vi + 2.0 * a * h)))
    v_mid = np.maximum(0.5 * (v[1:] + v[:-1]), 0.3)
    return float(np.sum(h / v_mid))


def _leg_physics(corridor) -> NonlinearTrainPhysics:
    ph = NonlinearTrainPhysics(mass_kg=corridor.mass_kg, car_scale=corridor.car_scale,
                               length_m=float(getattr(corridor, "train_length_m", 0.0)))
    ph.max_traction_accel = corridor.max_traction_accel
    ph.max_braking_decel = corridor.max_service_braking
    return ph


def simple_zones(L: float, rng) -> list:
    v = lambda: float(np.round(rng.uniform(12.5, 17.8), 1))
    if rng.uniform() < 0.6:
        return [SpeedLimitZone(0.0, L + 500.0, v(), "Single zone")]
    c = float(np.round(rng.uniform(0.3, 0.7) * L))
    return [SpeedLimitZone(0.0, c, v(), "Zone 1"), SpeedLimitZone(c, L + 500.0, v(), "Zone 2")]


def vary(scen: dict, seed: int) -> dict:
    rng = np.random.default_rng(seed * 6007 + 23)
    shift = 0.0
    for leg in scen["legs"]:
        cor = leg["corridor"]; L = float(leg["leg_length_m"])
        new = copy.copy(cor)
        d_t = 0.0
        if rng.uniform() < P_SIMPLE:
            t0 = min_running_time_s(cor, _leg_physics(cor))
            new.speed_zones = simple_zones(L, rng)
            d_t = float(np.round((min_running_time_s(new, _leg_physics(new)) - t0) * 2.0) / 2.0)
        new.start_time_s = cor.start_time_s + shift
        shift += d_t
        new.deadline_s = cor.deadline_s + shift
        n_need = int(math.ceil((new.deadline_s - new.start_time_s + 150.0) / 0.5)) + 40
        if len(leg["wind_profile"]) < n_need:
            leg["wind_profile"] = np.pad(np.asarray(leg["wind_profile"]), (0, n_need - len(leg["wind_profile"])), mode="edge")
        sig = getattr(new, "anemometer_sigma_mps2", None)
        if sig is not None and len(sig) < n_need:
            new.anemometer_sigma_mps2 = np.pad(np.asarray(sig), (0, n_need - len(sig)), mode="edge")
        leg.update({"corridor": new, "t_start": new.start_time_s, "deadline_s": new.deadline_s, "budget_s": leg["budget_s"] + d_t})
    return scen


def make_generator(base):
    def gen(seed, *a, **kw):
        return vary(base(seed, *a, **kw), int(seed))
    gen.__wrapped__ = base
    return gen


# Training and validation journeys of every learned method (our pilots and the learned literature baselines) use this
# mix; evaluation journeys never do. False restores the plain 5-zone training journeys.
TRAIN_ZONE_MIX = True


def training_journey(seed: int, **kw) -> dict:
    """Training/validation journey with the zone mix (same seed -> same journey for every learned method)."""
    from railroad_corridor import generate_multi_station_scenario
    scen = generate_multi_station_scenario(seed=seed, **kw)
    return vary(scen, int(seed)) if TRAIN_ZONE_MIX else scen
