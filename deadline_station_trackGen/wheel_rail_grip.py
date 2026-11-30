"""
Wheel-rail grip: plant-side creep-force contact with wheel-slide protection, and the onboard grip estimator.

Model (one equivalent wheelset, quasi-static creep; the wheel dynamics settle in milliseconds, far below the
0.5 s control step):
  * The drivetrain delivers the commanded force F_dem (traction or brake), as long as the contact can carry it.
  * The contact carries F = F_peak * tanh(s / (s0 * mu)), with s the creep (wheel slip speed / train speed) and
    mu the relative grip (1 = dry rail). F_peak = F_cap(mu) / ETA_WSP, where F_cap(mu) is the adhesion-limited
    capacity of the longitudinal model (full effort at the true grip). The initial slope F_peak / (s0 mu) does
    not depend on mu (Kalker's linear creep theory), so at light effort the creep hardly shows the grip; the
    curve bends, and reveals the grip, only near the adhesion limit (Polach 2005).
  * If F_dem exceeds ETA_WSP * F_peak the wheel starts to slip and wheel-slide protection (WSP) lowers the torque
    until the creep returns near the peak: the force delivered is then ETA_WSP * F_peak with a small regulation
    ripple, and the controller knows the torque it delivered.
Measurements (onboard): axle encoder (wheel speed) against a Doppler ground-speed radar give the creep; the
traction/brake controller knows the delivered force. Nothing is measured on the track.
"""
from __future__ import annotations

import math

import numpy as np

ETA_WSP = 0.97                 # share of the peak adhesion that WSP holds while regulating a slip
CREEP_S0 = 0.02 / math.atanh(ETA_WSP)   # creep scale: the WSP operating point is at 2 % creep on dry rail
CREEP_S0_LEG_SPREAD = 0.15     # per-leg log-std of the creep scale (rail condition), unknown to the estimator
WSP_RIPPLE = 0.03              # relative std of the force held by WSP while it regulates
RADAR_ACC_ABS_MPS = 0.02       # ground-speed radar accuracy: max(0.02 m/s, 0.2 % of speed)
RADAR_ACC_REL = 0.002
GRIP_MIN_SPEED_MPS = 2.0       # creep is not used below this speed (slip ratio ill-conditioned)
GRIP_MIN_EFFORT = 0.02         # nor at (almost) zero effort
GRIP_GRID = np.round(np.arange(0.50, 1.0501, 0.01), 6)
GRIP_RW_STD = 0.0015           # random-walk std of the grip per 0.5 s step (filter model)


def contact(f_dem: float, f_peak: float, mu: float, s0: float, ripple: float) -> tuple[float, float, bool]:
    """Plant contact: (force delivered, creep, WSP active) for a commanded force f_dem (signed)."""
    if f_peak <= 0.0 or f_dem == 0.0:
        return f_dem, 0.0, False
    eta = abs(f_dem) / f_peak
    sgn = 1.0 if f_dem > 0.0 else -1.0
    if eta <= ETA_WSP:
        return f_dem, sgn * s0 * mu * math.atanh(eta), False
    f_hold = ETA_WSP * f_peak * (1.0 + WSP_RIPPLE * ripple)
    f_hold = min(abs(f_dem), f_hold)
    return sgn * f_hold, sgn * s0 * mu * math.atanh(ETA_WSP), True


GRIP_SLOPE_GRID = np.exp(np.linspace(-3.0, 3.0, 13) * CREEP_S0_LEG_SPREAD)   # creep-scale factor k (s0 = k CREEP_S0)
GRIP_MODEL_REL = 0.05          # relative creep-curve shape error assumed by the filter


class GripEstimator:
    """
    Grid Bayesian filter on (creep-scale factor k, relative grip mu). The creep scale of the leg is unknown (rail
    condition) and, at moderate effort, a change of it looks like a grip change, so both are estimated: light
    effort mostly fixes k (initial slope), effort near the adhesion limit fixes mu (curvature), and a WSP event fixes
    mu directly from the force WSP could hold. Prior on mu from the weather service at departure; random walk on mu
    between steps (applied lazily, before the next measurement); shifted by the weather-service changes.
    """

    def __init__(self, mu0: float, sig0: float):
        self.g = GRIP_GRID
        self.k = GRIP_SLOPE_GRID
        self.h = float(self.g[1] - self.g[0])
        pm = np.exp(-0.5 * ((self.g - mu0) / max(1e-3, sig0)) ** 2)
        pk = np.exp(-0.5 * (np.log(self.k) / CREEP_S0_LEG_SPREAD) ** 2)
        p = np.outer(pk, pm)
        self.p = p / p.sum()
        self._w1 = (GRIP_RW_STD * GRIP_RW_STD) / (2.0 * self.h * self.h)   # 3-tap weight of one step
        self._n_pending = 0
        G = np.broadcast_to(self.g, self.p.shape)
        K = np.broadcast_to(self.k[:, None], self.p.shape)
        self._inv_g = ETA_WSP / G                       # eta = (f / f_cap_dry) * _inv_g
        self._s_scale = CREEP_S0 * K * G                # s_pred = _s_scale * atanh(eta)
        self._log_g = np.log(G)
        self._mean = float(pm @ self.g) / float(pm.sum())
        self.n_updates = 0

    def predict(self) -> None:
        self._n_pending += 1

    def _flush(self) -> None:
        n = self._n_pending
        self._n_pending = 0
        while n > 0:
            m = min(n, 20)
            n -= m
            w = min(0.25, self._w1 * m)
            p = self.p
            q = (1.0 - 2.0 * w) * p
            q[:, 1:] += w * p[:, :-1]
            q[:, :-1] += w * p[:, 1:]
            q[:, 0] += w * p[:, 0]
            q[:, -1] += w * p[:, -1]
            self.p = q

    def shift(self, d_mu: float) -> None:
        """Weather-service change along the route: move the grip belief by d_mu."""
        if abs(d_mu) < 1e-9:
            return
        self._flush()
        q = np.stack([np.interp(self.g - d_mu, self.g, row, left=0.0, right=0.0) for row in self.p])
        s = q.sum()
        if s > 1e-12:
            self.p = q / s
            self._mean = float(self.p.sum(axis=0) @ self.g)

    def update(self, f_del: float, f_cap_dry: float, creep_meas: float, wsp: bool, v_ground: float) -> None:
        """
        f_del: delivered force (signed, N); f_cap_dry: adhesion-limited capacity at mu = 1 in this direction (N);
        creep_meas: measured creep (signed); wsp: WSP regulating; v_ground: measured ground speed (m/s).
        """
        if f_cap_dry <= 0.0 or v_ground < GRIP_MIN_SPEED_MPS or abs(f_del) < GRIP_MIN_EFFORT * f_cap_dry:
            return
        self._flush()
        eta = (abs(f_del) / f_cap_dry) * self._inv_g
        if wsp:
            # The force WSP holds is ETA_WSP * f_peak(mu) = f_cap_dry * mu, up to the regulation ripple.
            r = (eta * (1.0 / ETA_WSP) - 1.0) / WSP_RIPPLE
            ll = -0.5 * r * r - self._log_g
        else:
            s_pred = self._s_scale * np.arctanh(np.minimum(eta, ETA_WSP))
            sig_v = max(RADAR_ACC_ABS_MPS, RADAR_ACC_REL * v_ground) / v_ground
            var = (sig_v * sig_v + 1e-10) + (GRIP_MODEL_REL * GRIP_MODEL_REL) * (s_pred * s_pred)
            r = abs(creep_meas) - s_pred
            # No slip although this mu could not carry the force: the delivered force rules it out.
            over = np.maximum(0.0, eta - ETA_WSP) * (1.0 / (WSP_RIPPLE * ETA_WSP))
            ll = -0.5 * (r * r / var + np.log(var) + over * over)
        q = self.p * np.exp(ll - ll.max())
        s = q.sum()
        if s > 1e-300:
            self.p = q * (1.0 / s)
            self._mean = float(self.p.sum(axis=0) @ self.g)
            self.n_updates += 1

    def mean(self) -> float:
        return self._mean

    def std(self) -> float:
        pm = self.p.sum(axis=0)
        return float(math.sqrt(max(0.0, pm @ ((self.g - self._mean) ** 2))))
