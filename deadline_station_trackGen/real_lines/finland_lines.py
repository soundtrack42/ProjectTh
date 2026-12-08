"""
Real Finnish track under the real-world (Digitraffic) journeys.

Data: snapshot of the Fintraffic Railway Infrastructure API (rata.digitraffic.fi/infra-api 0.8, revision 16615,
2026-11-27; CC BY 4.0) in data/real_lines/finland_infra/ (see SOURCE.txt).  The vertical geometry used here is
withdrawn from open data by the end of 2026, so the snapshot is the reference copy.

Every track is cut into one piece per line-km interval; all pieces form a vertex graph (joined where their geometry
meets, main tracks preferred), and each leg is routed over it from station A to station B (stations placed by
projecting their coordinates, converted to ETRS-TM35FIN, onto the network), then extended past B along the
straightest track.  Along the path:
  - grade from the line's computed track heights at the gradient break points (korkeuspisteet, N2000), constant
    between break points, signed by the travel direction in that line's km system;
  - speed limit for the multiple-unit class ("moo", Sn moottorijuna), direction-specific limits only in their
    direction;
  - signed curvature from the path's own surveyed geometry, heading change over a 60 m window; radii above 20 km
    are treated as straight.
Per line, each km position takes the longest main track that covers it (double track: one track, not a mix).
Positions are metres along the line from the kilometre posts' real lengths.

Journeys: every leg of a real-world journey keeps all its draws (length, mass, weather, wind, noise) and runs on the
real track from its real departure station along the line that leads toward its real next station, with a virtual
stop at the leg length; limits capped at our line speed; the deadline shifted by the change in minimum running time
(the rule of the Vaquero suite).
"""
from __future__ import annotations

import copy
import json
import math
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(PROJ))
sys.path.insert(0, str(PROJ.parent / "core"))

import vaquero_line as vq  # noqa: E402

FI_DIR = PROJ / "data" / "real_lines" / "finland_infra"
SOURCE = ("Fintraffic Railway Infrastructure API (Digitraffic) rev. 16615, 2026-11-27, CC BY 4.0; "
          "track heights, speed limits (class moo), surveyed geometry")
STRAIGHT = 1e15
R_STRAIGHT_M = 20000.0
SNAP_M = 400.0          # max distance from a station to a main track


# =====================================================================================================
# Coordinates: WGS84/ETRS89 -> ETRS-TM35FIN (UTM zone 35 on GRS80), Krueger series
# =====================================================================================================
def to_tm35(lat: float, lon: float) -> tuple[float, float]:
    a, f = 6378137.0, 1 / 298.257222101
    k0, lon0, fe = 0.9996, math.radians(27.0), 500000.0
    n = f / (2 - f)
    A = a / (1 + n) * (1 + n * n / 4 + n ** 4 / 64)
    al = [n / 2 - 2 * n * n / 3 + 5 * n ** 3 / 16, 13 * n * n / 48 - 3 * n ** 3 / 5, 61 * n ** 3 / 240]
    phi, lam = math.radians(lat), math.radians(lon) - lon0
    e = math.sqrt(f * (2 - f))
    t = math.sinh(math.atanh(math.sin(phi)) - e * math.atanh(e * math.sin(phi)))
    xi, eta = math.atan(t / math.cos(lam)), math.atanh(math.sin(lam) / math.sqrt(1 + t * t))
    x = xi + sum(al[j] * math.sin(2 * (j + 1) * xi) * math.cosh(2 * (j + 1) * eta) for j in range(3))
    y = eta + sum(al[j] * math.cos(2 * (j + 1) * xi) * math.sinh(2 * (j + 1) * eta) for j in range(3))
    return fe + k0 * A * y, k0 * A * x


# =====================================================================================================
# Snapshot: tracks split into per-line pieces
# =====================================================================================================
@lru_cache(maxsize=1)
def _km_offsets() -> dict[str, dict[int, float]]:
    """Metres from km 0 to the start of each km, per line, from the km posts' real lengths."""
    posts: dict[str, dict[int, float]] = {}
    for v in json.loads((FI_DIR / "kilometrimerkit.json").read_text()).values():
        p = v[0]
        posts.setdefault(p["ratanumero"], {})[int(p["ratakm"])] = float(p.get("pituus") or 1000.0)
    out = {}
    for rn, lens in posts.items():
        cum, off = 0.0, {}
        for km in range(0, max(lens) + 2):
            off[km] = cum
            cum += lens.get(km, 1000.0)
        out[rn] = off
    return out


def _m(rn: str, ratakm: int, etaisyys: float) -> float:
    off = _km_offsets().get(rn)
    if off is None or ratakm not in off:
        return ratakm * 1000.0 + etaisyys
    return off[ratakm] + etaisyys


def _interval_m(iv: dict) -> tuple[str, float, float]:
    rn = iv["ratanumero"]
    return rn, _m(rn, iv["alku"]["ratakm"], iv["alku"]["etaisyys"]), _m(rn, iv["loppu"]["ratakm"], iv["loppu"]["etaisyys"])


def _loc_m(loc: dict) -> tuple[str, float]:
    k = loc.get("kmetaisyys", loc)
    return loc["ratanumero"], _m(loc["ratanumero"], k["ratakm"], k["etaisyys"])


@lru_cache(maxsize=1)
def _pieces() -> list[dict]:
    """Every track (main and side) cut into one piece per line-km interval, with its sub-polyline; the geometry
    runs in increasing km and is split in proportion to the interval lengths."""
    out = []
    for f in sorted(FI_DIR.glob("raiteet_*.json")):
        for v in json.loads(f.read_text()).values():
            t = v[0]
            if not t.get("geometria") or not t.get("ratakmvalit"):
                continue
            P = np.array([p for ls in t["geometria"] for p in ls], dtype=float)
            keep = np.concatenate([[True], np.any(np.abs(np.diff(P, axis=0)) > 1e-6, axis=1)])
            P = P[keep]
            if len(P) < 2:
                continue
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
            ivs = [_interval_m(iv) for iv in t["ratakmvalit"]]
            lens = np.array([max(b - a, 0.0) for _, a, b in ivs])
            if lens.sum() <= 0:
                continue
            cuts = np.concatenate([[0.0], np.cumsum(lens) / lens.sum()]) * s[-1]
            for (rn, a, b), c0, c1 in zip(ivs, cuts[:-1], cuts[1:]):
                q = np.concatenate([[c0], s[(s > c0) & (s < c1)], [c1]])
                sub = np.column_stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])])
                if len(sub) >= 2 and c1 - c0 > 1.0:
                    out.append(dict(rn=rn, a=a, b=b, P=sub, main=bool(t.get("paaraide")), t=t))
    return out


# =====================================================================================================
# Line profiles (grade and limits in each line's km system)
# =====================================================================================================
class LineProfile:
    """1 m profile of one line number in increasing km: grade (per mille), limit per direction (m/s).
    Each position takes the longest main-track piece that covers it."""

    def __init__(self, rn: str):
        self.rn = rn
        segs = [p for p in _pieces() if p["rn"] == rn and p["b"] - p["a"] > 20.0]
        if not segs:
            raise KeyError(f"no tracks on line {rn}")
        segs.sort(key=lambda p: (not p["main"], -(p["b"] - p["a"])))
        self.m0 = math.floor(min(p["a"] for p in segs))
        self.n = int(math.ceil(max(p["b"] for p in segs) - self.m0)) + 1
        grade = np.full(self.n, np.nan)
        vup = np.full(self.n, np.nan)
        vdn = np.full(self.n, np.nan)
        gown = np.zeros(self.n, bool)
        vown = np.zeros(self.n, bool)
        for p in segs:
            i0, i1 = int(round(p["a"] - self.m0)), int(round(p["b"] - self.m0))
            sl = slice(i0, i1 + 1)
            g = self._grade(p["t"], p["a"], p["b"])
            if g is not None:
                f = ~gown[sl]
                grade[sl][f] = g[f]
                gown[sl] |= True
            up, dn = self._limits(p["t"], p["a"], p["b"])
            f = ~vown[sl] & ~np.isnan(up)
            vup[sl][f] = up[f]
            vdn[sl][f] = np.where(np.isnan(dn), up, dn)[f]
            vown[sl] |= ~np.isnan(up)
        self.coverage = float(np.mean(gown))
        idx = np.arange(self.n)
        self.grade = np.interp(idx, idx[gown], grade[gown]) if gown.any() else np.zeros(self.n)
        self.v_up = np.interp(idx, idx[vown], vup[vown]) if vown.any() else np.full(self.n, np.nan)
        self.v_dn = np.interp(idx, idx[vown], vdn[vown]) if vown.any() else np.full(self.n, np.nan)

    def _grade(self, t, a, b) -> np.ndarray | None:
        pts = sorted({_loc_m(p["sijainti"])[1]: p["korkeusN2000"] for p in t.get("korkeuspisteet") or []
                      if p.get("korkeusN2000") is not None and p["sijainti"]["ratanumero"] == self.rn}.items())
        n = int(round(b - self.m0)) - int(round(a - self.m0)) + 1
        out = np.full(n, np.nan)
        for (x0, h0), (x1, h1) in zip(pts, pts[1:]):
            if x1 - x0 >= 1.0:
                out[max(0, int(round(x0 - a))):min(n, int(round(x1 - a)))] = 1000.0 * (h1 - h0) / (x1 - x0)
        if np.isnan(out).all():
            for p in t.get("kaltevuudenmuutospisteet") or []:       # single break point: its stated slope
                s = p.get("nousevaKaltevuus")
                s = s.get("kaltevuus") if isinstance(s, dict) else s
                if s is not None and p["sijainti"]["ratanumero"] == self.rn:
                    out[:] = 1000.0 * float(s)
                    break
        if np.isnan(out).all():
            return None
        ok = ~np.isnan(out)
        idx = np.arange(n)
        return np.interp(idx, idx[ok], out[ok])

    def _limits(self, t, a, b) -> tuple[np.ndarray, np.ndarray]:
        n = int(round(b - self.m0)) - int(round(a - self.m0)) + 1
        up = np.full(n, np.nan)
        dn = np.full(n, np.nan)
        for r in t.get("nopeusrajoitukset") or []:
            rn, x0, x1 = _interval_m(r["ratakmvali"])
            if rn != self.rn:
                continue
            lim = r["nopeusrajoitukset"]
            v = (lim.get("moo") or lim.get("vet") or {}).get("nopeus")
            if v is None:
                vs = [x.get("nopeus") for x in lim.values() if x.get("nopeus")]
                if not vs:
                    continue
                v = min(vs)
            i0 = max(0, int(round(min(x0, x1) - a)))
            i1 = min(n, int(round(max(x0, x1) - a)) + 1)
            d = r.get("suunnattu")
            for arr, dirn in ((up, "nouseva"), (dn, "laskeva")):
                if d in (None, dirn):
                    seg = arr[i0:i1]
                    arr[i0:i1] = np.where(np.isnan(seg), v / 3.6, np.minimum(seg, v / 3.6))
        return up, dn

    def at(self, m: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i = np.clip(np.round(m - self.m0).astype(int), 0, self.n - 1)
        g = self.grade[i] * direction
        v = np.where(direction > 0, self.v_up[i], self.v_dn[i])
        return g, v


@lru_cache(maxsize=128)
def line_profile(rn: str) -> LineProfile:
    return LineProfile(rn)


# =====================================================================================================
# Track network and routing
# =====================================================================================================
JOIN_M = 3.0


@lru_cache(maxsize=1)
def _graph():
    """Vertex graph of all pieces: vertices carry (line, km metres); piece ends join any vertex within 3 m."""
    xy, rn, mm, main = [], [], [], []
    adj: list[list[tuple[int, float]]] = []
    ends = []
    for pi, p in enumerate(_pieces()):
        P = p["P"]
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        ms = p["a"] + (p["b"] - p["a"]) * s / max(s[-1], 1e-9)
        base = len(xy)
        for j in range(len(P)):
            xy.append(P[j]); rn.append(p["rn"]); mm.append(ms[j]); main.append(p["main"]); adj.append([])
        w = 1.0 if p["main"] else 3.0                                # prefer main tracks
        for j in range(len(P) - 1):
            d = float(s[j + 1] - s[j])
            adj[base + j].append((base + j + 1, d * w))
            adj[base + j + 1].append((base + j, d * w))
        ends += [base, base + len(P) - 1]
    XY = np.array(xy)
    cell = {}
    for i, (x, y) in enumerate(XY):
        cell.setdefault((int(x // 10), int(y // 10)), []).append(i)
    for i in ends:
        x, y = XY[i]
        cx, cy = int(x // 10), int(y // 10)
        for gx in (cx - 1, cx, cx + 1):
            for gy in (cy - 1, cy, cy + 1):
                for j in cell.get((gx, gy), ()):
                    if j != i and math.hypot(XY[j, 0] - x, XY[j, 1] - y) <= JOIN_M:
                        adj[i].append((j, 0.01))
                        adj[j].append((i, 0.01))
    return XY, rn, np.array(mm), np.array(main), adj, cell


def _nearest_vertices(pt, radius=SNAP_M, main_only=True):
    XY, _rn, _mm, main, _adj, cell = _graph()
    r = int(radius // 10) + 1
    cx, cy = int(pt[0] // 10), int(pt[1] // 10)
    out = []
    for gx in range(cx - r, cx + r + 1):
        for gy in range(cy - r, cy + r + 1):
            for j in cell.get((gx, gy), ()):
                if main_only and not main[j]:
                    continue
                d = math.hypot(XY[j, 0] - pt[0], XY[j, 1] - pt[1])
                if d <= radius:
                    out.append((d, j))
    return sorted(out)


def _dijkstra(src: list[int], dst: set[int], max_cost: float):
    _XY, _rn, _mm, _main, adj, _c = _graph()
    import heapq
    dist = {s: 0.0 for s in src}
    prev = {}
    pq = [(0.0, s) for s in src]
    heapq.heapify(pq)
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, 1e18):
            continue
        if u in dst:
            path = [u]
            while path[-1] in prev:
                path.append(prev[path[-1]])
            return path[::-1]
        if d > max_cost:
            break
        for v, w in adj[u]:
            nd = d + w
            if nd < dist.get(v, 1e18):
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return None


def _extend(path: list[int], need_m: float) -> list[int]:
    """Continue past the last vertex along the straightest connected track until `need_m` more metres."""
    XY, _rn, _mm, main, adj, _c = _graph()
    seen = set(path)
    got = 0.0
    while got < need_m and len(path) >= 2:
        u = path[-1]
        w0 = next((x for x in reversed(path[:-1]) if math.hypot(*(XY[u] - XY[x])) > 0.5), None)
        if w0 is None:
            break
        h0 = math.atan2(XY[u, 1] - XY[w0, 1], XY[u, 0] - XY[w0, 0])
        best = None
        for v, _w in adj[u]:
            if v in seen:
                continue
            if math.hypot(*(XY[v] - XY[u])) < 0.5:                  # joined duplicate vertex: step through
                cand = v
                turn = 0.0
            else:
                cand = v
                turn = abs((math.atan2(XY[v, 1] - XY[u, 1], XY[v, 0] - XY[u, 0]) - h0 + math.pi) % (2 * math.pi) - math.pi)
            key = (turn > 0.35, not main[cand], turn)
            if best is None or key < best[0]:
                best = (key, cand)
        if best is None or best[0][0]:
            break
        v = best[1]
        got += math.hypot(*(XY[v] - XY[u]))
        seen.add(v)
        path.append(v)
    return path


def route(lat_a, lon_a, lat_b, lon_b, need_m: float):
    """Track path (vertex list) from station A to station B over the network, extended past B to `need_m`."""
    pa, pb = np.array(to_tm35(lat_a, lon_a)), np.array(to_tm35(lat_b, lon_b))
    sa = [j for _d, j in _nearest_vertices(pa)[:40]] or [j for _d, j in _nearest_vertices(pa, 900.0, False)[:40]]
    sb = {j for _d, j in _nearest_vertices(pb)[:80]} or {j for _d, j in _nearest_vertices(pb, 900.0, False)[:80]}
    if not sa or not sb:
        return None
    path = _dijkstra(sa, sb, max_cost=6.0 * float(np.hypot(*(pa - pb))) + 5000.0)
    if path is None:
        return None
    XY = _graph()[0]
    path = _cut_reversal(path)
    L = float(np.sum(np.hypot(*np.diff(XY[path], axis=0).T)))
    if L < need_m:
        path = _cut_reversal(_extend(path, need_m - L))
    return path


def _cut_reversal(path: list[int]) -> list[int]:
    """Truncates the path where it doubles back (heading change > 120 deg between consecutive moves)."""
    XY = _graph()[0]
    last_h, keep = None, [path[0]]
    for v in path[1:]:
        d = XY[v] - XY[keep[-1]]
        if math.hypot(*d) < 0.5:
            keep.append(v)
            continue
        h = math.atan2(d[1], d[0])
        if last_h is not None and abs((h - last_h + math.pi) % (2 * math.pi) - math.pi) > 2.1:
            break
        last_h = h
        keep.append(v)
    return keep


def path_profile(path: list[int], length_m: float, v_cap: float) -> dict:
    """1 m arrays along the path: grade and limit from the lines' km systems, signed curvature from the geometry."""
    XY, rn, mm, _main, _adj, _c = _graph()
    P = XY[path]
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
    keep = np.concatenate([[True], np.diff(s) > 1e-6])
    P, s, idx = P[keep], s[keep], np.array(path)[keep]
    n = int(length_m) + 1
    q = np.minimum(np.arange(n, dtype=float), s[-1])
    seg = np.clip(np.searchsorted(s, q, side="right") - 1, 0, len(s) - 2)
    u = (q - s[seg]) / np.maximum(s[seg + 1] - s[seg], 1e-9)
    i0, i1 = idx[seg], idx[seg + 1]
    same = np.array([rn[a] == rn[b] for a, b in zip(i0, i1)])
    mq = np.where(same, mm[i0] + u * (mm[i1] - mm[i0]), mm[i0])
    dm = np.where(same, mm[i1] - mm[i0], 0.0)
    dirn = np.sign(dm)
    # carry the direction over joins / zero-length edges
    last = 1.0
    for k in range(n):
        if dirn[k] == 0:
            dirn[k] = last
        else:
            last = dirn[k]
    grade = np.zeros(n)
    vmax = np.full(n, np.nan)
    lines = np.array([rn[a] for a in i0])
    for name in set(lines):
        sel = lines == name
        try:
            prof = line_profile(name)
        except KeyError:
            continue
        g, v = prof.at(mq[sel], dirn[sel])
        grade[sel] = g
        vmax[sel] = v
    vmax = np.where(np.isnan(vmax), v_cap, vmax)
    # signed curvature from the path itself (right turn positive), 60 m window, radii > 20 km straight
    x = np.interp(np.arange(0.0, s[-1], 5.0), s, P[:, 0])
    y = np.interp(np.arange(0.0, s[-1], 5.0), s, P[:, 1])
    hd = np.unwrap(np.arctan2(np.diff(y), np.diff(x)))
    w = 6
    k = np.zeros(hd.size)
    for i in range(hd.size):
        lo, hi = max(0, i - w), min(hd.size - 1, i + w)
        if hi > lo:
            k[i] = -(hd[hi] - hd[lo]) / ((hi - lo) * 5.0)
    k = np.where(np.abs(k) < 1.0 / R_STRAIGHT_M, 0.0, k)
    kq = np.interp(q, np.arange(hd.size) * 5.0 + 2.5, k) if hd.size else np.zeros(n)
    radius = np.where(np.abs(kq) < 1e-12, STRAIGHT, 1.0 / np.where(kq == 0, 1.0, kq))
    return dict(grade_permille=grade, radius_m=radius, vmax_mps=vmax, path_len_m=float(s[-1]),
                lines=sorted(set(lines), key=list(lines).index))


# =====================================================================================================
# Plant hook and journeys
# =====================================================================================================
class ArrayLine(vq.VaqueroLine):
    """VaqueroLine from in-memory arrays (one oriented leg window, PK 0 = departure station)."""

    def __init__(self, grade_permille, radius_m, vmax_mps, source: str):
        g = 9.81
        self.pk0 = 0.0
        self.n = int(len(grade_permille))
        self.pk_end = float(self.n - 1)
        self.grade_permille = np.asarray(grade_permille, float)
        self.radius_m = np.asarray(radius_m, float)
        self.vmax_mps = np.asarray(vmax_mps, float)
        self.source = source
        r = np.abs(self.radius_m)
        ga = g * self.grade_permille / 1000.0
        ca = np.where(r >= vq.STRAIGHT_R_M, 0.0, g / np.maximum(r, 1.0))
        self._ga, self._ca = ga.tolist(), ca.tolist()
        self._gcum = np.concatenate([[0.0], np.cumsum(ga)]).tolist()
        self._ccum = np.concatenate([[0.0], np.cumsum(ca)]).tolist()


def to_real_track(scen: dict, v_cap: float = vq.DEFAULT_V_CAP_MPS, key_prefix: str = "fi") -> dict:
    shift = 0.0
    n_real = 0
    for leg in scen["legs"]:
        cor = leg["corridor"]
        L = float(leg["leg_length_m"])
        path = None
        if all(k in leg for k in ("lat_a", "lon_a", "lat_b", "lon_b")):
            path = route(leg["lat_a"], leg["lon_a"], leg["lat_b"], leg["lon_b"], L + 600.0)
        if path is None:
            leg["real_track"] = None
            new = copy.copy(cor)
            new.start_time_s = cor.start_time_s + shift
            new.deadline_s = cor.deadline_s + shift
            leg.update({"corridor": new, "t_start": new.start_time_s, "deadline_s": new.deadline_s})
            continue
        w = path_profile(path, L + 600.0, v_cap)
        key = f"{key_prefix}:{leg['lat_a']:.5f}:{leg['lon_a']:.5f}:{leg['lat_b']:.5f}:{leg['lon_b']:.5f}:{L:.0f}"
        line = ArrayLine(w["grade_permille"], w["radius_m"], w["vmax_mps"],
                         f"FI lines {'/'.join(w['lines'])} | {SOURCE}")
        vq._LINE_CACHE[key] = line
        t_syn = vq.min_running_time_s(cor, vq._leg_physics(cor))
        zones = line.capped_zones(0.0, L, v_cap)
        new = copy.copy(cor)
        new.speed_zones = zones
        new.route_name = f"{cor.route_name} | real track FI {'/'.join(w['lines'])}"
        new.real_track_pk0 = 0.0
        new.real_track_service = key
        ph_real = vq._leg_physics(new)
        vq.attach_real_track(ph_real, new)
        d_t = float(np.round((vq.min_running_time_s(new, ph_real) - t_syn) * 2.0) / 2.0)
        new.start_time_s = cor.start_time_s + shift
        shift += d_t
        new.deadline_s = cor.deadline_s + shift
        n_need = int(math.ceil((new.deadline_s - new.start_time_s + 150.0) / 0.5)) + 40
        if len(leg["wind_profile"]) < n_need:
            leg["wind_profile"] = np.pad(np.asarray(leg["wind_profile"]), (0, n_need - len(leg["wind_profile"])), mode="edge")
        sig = getattr(new, "anemometer_sigma_mps2", None)
        if sig is not None and len(sig) < n_need:
            new.anemometer_sigma_mps2 = np.pad(np.asarray(sig), (0, n_need - len(sig)), mode="edge")
        rr = np.abs(line.radius_m[:int(L) + 1])
        leg.update({
            "corridor": new, "t_start": new.start_time_s, "deadline_s": new.deadline_s,
            "budget_s": leg["budget_s"] + d_t, "deadline_shift_s": d_t,
            "real_track": {"lines": w["lines"], "path_len_m": w["path_len_m"]},
            "grade_min_permille": float(line.grade_permille[:int(L) + 1].min()),
            "grade_max_permille": float(line.grade_permille[:int(L) + 1].max()),
            "min_radius_m": float(rr[rr < vq.STRAIGHT_R_M].min()) if np.any(rr < vq.STRAIGHT_R_M) else float("inf"),
            "v_limit_min_mps": float(min(z.v_limit_mps for z in zones)),
        })
        n_real += 1
    scen["total_scheduled_time_s"] = scen["legs"][-1]["deadline_s"] - scen["legs"][0]["t_start"]
    scen["track_source"] = SOURCE
    scen["track_real_legs"] = n_real
    scen["track_v_cap_mps"] = v_cap
    return scen


def make_fetch_wrapper(base_fetch, v_cap: float = vq.DEFAULT_V_CAP_MPS):
    def fetch(*a, **kw):
        return to_real_track(base_fetch(*a, **kw), v_cap=v_cap)
    fetch.__wrapped__ = base_fetch
    return fetch
