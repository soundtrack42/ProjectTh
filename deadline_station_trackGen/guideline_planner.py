"""Guideline planner: a global energy-optimal speed guideline per leg plus cheap local corrections.

Global guideline (computed once at departure, with the identified mass and the measured wind):
  dynamic programming in the space domain over (position, speed); stage cost = traction work per unit mass
  + w_acc * a^2 * dx (smoothness) + lambda * dt; lambda is bisected so that the planned running time equals the
  remaining time minus a reserve. Exact nonlinear resistance (Davis + grade + curve - wind), comfort and traction
  limits, speed limits, stop at the platform.
Local correction (every 4 s macro step, O(1)): the remaining guideline is time-scaled so that it ends on time
  from the current position ("retime"). Optional replan: if the time deviation exceeds a threshold, the DP is
  re-solved from the current state over the remaining distance (coarser grid).
The command follows the same interface as the other trajectory pilots (target speed, a_start, b_land), so it runs
through the shared C^2 shaper and MPC.
"""
from __future__ import annotations
import time
import numpy as np
from literature_baselines import encode_action, naive_pace, _plan_physics, _clip
from eco_governor import EcoConfig

REGEN = 0.46 * 0.7   # recovered share of braking work (plant: 0.46 x blend)


def _dp_guideline(env, x0: float, v0: float, T_target: float, n_seg: int, dv: float, w_acc: float):
    cor = env.corridor
    ph, m_eff, rho_air = _plan_physics(env)
    S = max(1.0, cor.station_x_m - x0)
    xs = x0 + (S / n_seg) * np.arange(n_seg + 1)
    dx = S / n_seg
    vmax = max(cor.get_speed_limit(x) for x in xs)
    V = np.arange(0.0, vmax + 1e-9, dv)
    nv = len(V)
    vlim = np.array([cor.get_speed_limit(min(cor.station_x_m, x)) - 0.25 for x in xs])
    # Mean rates the shared shaper actually executes: half-cosine ramps average 2/pi of their peak rate
    # (departure up to 1.18 m/s^2 peak, landing at b_land = 0.78 m/s^2 peak).
    a_c, b_c = (2.0 / np.pi) * min(1.18, cor.comfort_accel_max), (2.0 / np.pi) * 0.78
    ec = EcoConfig()
    a_trac_max = ph.max_traction_accel * ph.M / m_eff
    va, vb = V[:, None], V[None, :]
    vm = 0.5 * (va + vb)
    acc = (vb ** 2 - va ** 2) / (2.0 * dx)
    with np.errstate(divide="ignore"):
        dt = np.where(vm > 0.05, dx / np.maximum(vm, 1e-9), np.inf)
    a_tr = ph.max_traction_accel * np.where(vm <= 14.0, 1.0, 14.0 / np.maximum(vm, 1e-9))
    feas_acc = (acc <= np.minimum(a_c, a_tr) + 1e-9) & (acc >= -b_c - 1e-9)
    # per-stage resistance (accel units), work and validity
    work, valid = [], []
    for i in range(n_seg):
        xm = xs[i] + 0.5 * dx
        g = (ph.grade_resistance(xm) + ph.curve_resistance(xm)) / m_eff
        r = (ph.C * rho_air + ph.B * vm + ph.A * rho_air * vm ** 2) / m_eff + g - env.d_hat
        f = acc + r
        # Empirical drivetrain efficiency (copper, slew, ramp and field-weakening losses) and regenerative credit
        u = np.clip(f / a_trac_max, 0.0, 1.0)
        a_pk = (np.pi / 2.0) * np.maximum(acc, 0.0)
        eta = np.clip(ec.eta_max - ec.k_cu * u * u - ec.k_slew * np.maximum(0.0, a_pk - 0.52) ** 2
                      - ec.k_ramp * np.maximum(0.0, a_pk - ec.a_ramp) - ec.k_fw * np.maximum(0.0, vm - ec.v_knee) ** 2,
                      0.58, ec.eta_max)
        e_tr = np.maximum(f, 0.0) / eta - REGEN * np.maximum(-f, 0.0)
        w = e_tr * dx + w_acc * acc ** 2 * dx
        ok = feas_acc & (V[None, :] <= vlim[i + 1] + 1e-9) & (V[:, None] <= vlim[i] + max(0.5, dv) + 1e-9) & np.isfinite(dt)
        work.append(w); valid.append(ok)
    i0 = int(np.argmin(np.abs(V - v0)))

    def solve(lam):
        J = np.where(V <= dv * 0.5, 0.0, np.inf)               # stop at the platform
        pol = []
        for i in range(n_seg - 1, -1, -1):
            C = np.where(valid[i], work[i] + lam * dt + J[None, :], np.inf)
            k = np.argmin(C, axis=1)
            pol.append(k)
            J = C[np.arange(nv), k]
        pol.reverse()
        idx = [i0]
        for i in range(n_seg):
            idx.append(int(pol[i][idx[-1]]))
        v = V[idx]
        seg_t = np.array([dt[idx[i], idx[i + 1]] for i in range(n_seg)])
        return v, seg_t, J[i0]

    lo, hi = 0.0, 50.0
    best = None
    for _ in range(18):
        lam = 0.5 * (lo + hi)
        v, seg_t, J0 = solve(lam)
        T = seg_t.sum() if np.isfinite(J0) else np.inf
        if T > T_target:
            lo = lam
        else:
            hi = lam; best = (v, seg_t)
    if best is None:
        v, seg_t, _ = solve(hi)
        best = (v, seg_t)
    v, seg_t = best
    ts = np.concatenate([[0.0], np.cumsum(seg_t)])
    return xs, v, ts


class GuidelinePilot:
    """mode: 'open' (guideline only), 'retime' (+ local time scaling), 'replan' (+ re-solve on large deviation)."""

    def __init__(self, name: str, mode: str = "retime", reserve_s: float = 1.0, n_seg: int = 120, dv: float = 0.2,
                 w_acc: float = 0.6, replan_thresh_s: float = 2.0):
        self.name, self.mode = name, mode
        self.reserve_s, self.n_seg, self.dv, self.w_acc, self.replan_thresh_s = reserve_s, n_seg, dv, w_acc, replan_thresh_s
        self.plan = None
        self.t0 = 0.0
        self.plan_cpu_s, self.replan_cpu_s, self.replans = [], [], 0

    def reset_leg(self, env) -> None:
        self.plan = None
        env.pilot_filter = None

    def _make_plan(self, env, n_seg, dv):
        c = time.thread_time()
        T_tgt = max(5.0, env.corridor.deadline_s - env.t_curr - self.reserve_s)
        xs, vs, ts = _dp_guideline(env, env.x_curr, max(0.0, env.v_meas), T_tgt, n_seg, dv, self.w_acc)
        self.plan, self.t0 = (xs, vs, ts), env.t_curr
        return time.thread_time() - c

    def act(self, env, obs) -> np.ndarray:
        cor = env.corridor
        x, v = env.x_curr, max(0.0, env.v_meas)
        if self.plan is None:                                   # at the platform, before departure
            self.plan_cpu_s.append(self._make_plan(env, self.n_seg, self.dv))
        if cor.station_x_m - x < 150.0 or env.shaper.in_landing:
            return encode_action(env, naive_pace(env))
        xs, vs, ts = self.plan
        T_rem = cor.deadline_s - env.t_curr - self.reserve_s
        t_plan_rem = ts[-1] - float(np.interp(x, xs, ts))
        if self.mode == "replan" and abs(T_rem - t_plan_rem) > self.replan_thresh_s and cor.station_x_m - x > 400.0:
            self.replan_cpu_s.append(self._make_plan(env, max(40, self.n_seg // 2), 2 * self.dv))
            self.replans += 1
            xs, vs, ts = self.plan
            t_plan_rem = ts[-1] - float(np.interp(x, xs, ts))
        look = x + max(2.0, v) * 4.0
        v_tgt = float(np.interp(look, xs, vs))
        if self.mode in ("retime", "replan"):
            k = _clip(t_plan_rem / max(1.0, T_rem), 0.7, 1.4)   # >1: behind the guideline -> faster
            v_tgt *= k
        v_tgt = _clip(v_tgt, 1.5, cor.get_speed_limit(x))
        i = int(np.clip(np.searchsorted(xs, x), 1, len(xs) - 1))
        a_pl = (vs[i] ** 2 - vs[i - 1] ** 2) / (2.0 * (xs[i] - xs[i - 1]))
        a_start = _clip(a_pl, 0.74, 1.18) if v_tgt > v + 0.3 else 0.96
        return encode_action(env, v_tgt, a_start, 0.78)


GUIDE_NAMES = ["19. Guideline DP (open loop)", "20. Guideline DP + local retime", "21. Guideline DP + retime + replan"]


def guideline_factories() -> dict:
    return {GUIDE_NAMES[0]: lambda: GuidelinePilot(GUIDE_NAMES[0], "open"),
            GUIDE_NAMES[1]: lambda: GuidelinePilot(GUIDE_NAMES[1], "retime"),
            GUIDE_NAMES[2]: lambda: GuidelinePilot(GUIDE_NAMES[2], "replan")}
