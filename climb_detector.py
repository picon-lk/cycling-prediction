"""
climb_detector.py
==================
Detect and classify climbs from a GPX route with an asymmetric,
multiscale version of a wavelet transform.

THE IDEA
--------
A symmetric wavelet (e.g. Ricker/"Mexican hat") correlates the signal
with a bump centered at x, so it responds to symmetric rise-then-fall
shapes -- good for a mountain peak, bad for a climb (a climb doesn't
care what happens before its bottom or after its top: fast descent,
plateau, summit finish, another climb right behind it...).

What we want at scale s is the average grade over the *forward* window
[x, x+s]. That's a box filter applied to the grade (derivative) signal.
Since elevation e(x) is the antiderivative of grade, box-filtering the
derivative collapses to a plain two-tap difference of elevation itself:

    M(s, x) = 100 * (e(x + s) - e(x)) / s

The kernel is just two taps, s apart, both on the *same side* of x --
asymmetric by construction, and it matches how climbs are defined in
the real world (top elevation minus bottom elevation, over the length).

It's also cheap: a generic kernel of width s costs O(s) per sample,
but ours always has exactly 2 non-zero taps regardless of s (because we
filter the antiderivative, not the signal), so one scale is one
vectorized subtraction, independent of how large s is. Stacking S scales
over N points costs O(N*S), no FFT required.

Stacking this over many scales s gives a 2D matrix (scale x position,
value = grade) -- a "climb scalogram" -- which is what gets visualized.

Climbs are then extracted from that matrix with 1D non-max suppression
(same idea as NMS on boxes in object detection): every (scale, position)
cell above a grade threshold is a candidate climb, scored, and the best
non-overlapping ones are kept.
"""

import xml.etree.ElementTree as ET
import numpy as np
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

GPX_NS = "{http://www.topografix.com/GPX/1/1}"
EARTH_R = 6371000.0  # meters
CAT_COLORS = {"HC": "#7b1fa2", "1": "#d32f2f", "2": "#f57c00", "3": "#fbc02d", "4": "#7cb342"}


# ----------------------------------------------------------------------
# GPX -> uniform, smoothed elevation profile
# ----------------------------------------------------------------------

def load_profile(gpx_path, dx=10.0, smooth_window_m=150.0):
    """
    Parse a GPX track and return (dist, ele): two 1D arrays sampled on a
    uniform distance grid every `dx` meters, with elevation smoothed
    over ~`smooth_window_m` meters to remove GPS noise.
    """
    tree = ET.parse(gpx_path)
    lat, lon, ele = [], [], []
    for trkpt in tree.getroot().iter(f"{GPX_NS}trkpt"):
        lat.append(float(trkpt.attrib["lat"]))
        lon.append(float(trkpt.attrib["lon"]))
        e = trkpt.find(f"{GPX_NS}ele")
        ele.append(float(e.text) if e is not None else np.nan)
    lat, lon, ele = np.array(lat), np.array(lon), np.array(ele)

    # cumulative distance via haversine between consecutive points
    lat1, lon1, lat2, lon2 = map(np.radians, (lat[:-1], lon[:-1], lat[1:], lon[1:]))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    step = 2 * EARTH_R * np.arcsin(np.sqrt(a))
    raw_dist = np.concatenate([[0.0], np.cumsum(step)])

    keep = np.concatenate([[True], np.diff(raw_dist) > 0])  # drop duplicate points
    raw_dist, ele = raw_dist[keep], ele[keep]

    # resample onto a uniform grid so "s meters ahead" is a fixed array offset
    dist = np.arange(0, raw_dist[-1], dx)
    ele = np.interp(dist, raw_dist, ele)

    win = max(5, int(smooth_window_m / dx)) | 1  # force odd
    win = min(win, len(ele) - 1 - (len(ele) % 2 == 0))
    ele = savgol_filter(ele, window_length=win, polyorder=3 if win > 3 else 1)

    return dist, ele


# ----------------------------------------------------------------------
# The asymmetric multiscale transform ("climb scalogram")
# ----------------------------------------------------------------------

def climb_scalogram(dist, ele, smin_m=250.0, smax_m=25000.0, n_scales=100):
    """
    Build M[s, x] = 100 * (ele[x+s] - ele[x]) / s for a log-spaced set
    of scales s (in meters). Returns (scales, grade_matrix) where
    grade_matrix has shape (n_scales, len(dist)), NaN past the end of
    the route.
    """
    dx = dist[1] - dist[0]
    n = len(dist)
    smax_m = max(smax_m, smin_m * 1.5)
    scales = np.geomspace(smin_m, smax_m, n_scales)

    grade = np.full((n_scales, n), np.nan)
    for i, s in enumerate(scales):
        off = max(1, round(s / dx))
        if off >= n:
            continue
        seg = (ele[off:] - ele[:-off]) / (off * dx) * 100.0
        grade[i, : len(seg)] = seg

    return scales, grade


# ----------------------------------------------------------------------
# Turning the matrix into discrete, classified climbs
# ----------------------------------------------------------------------

def classify(score):
    """Map a length*grade^2-style score to Cat 4/3/2/1/HC. Tune freely."""
    for threshold, label in ((75, "4"), (150, "3"), (300, "2"), (600, "1")):
        if score < threshold:
            return label
    return "HC"


def steepest_subwindow(ele, dx, i0, i1, sub_m=300.0):
    """Steepest `sub_m`-scale grade found inside samples [i0, i1]."""
    off = max(1, round(sub_m / dx))
    seg = ele[i0:i1 + 1]
    if len(seg) <= off:
        return 100.0 * (seg[-1] - seg[0]) / (max(len(seg) - 1, 1) * dx)
    diffs = (seg[off:] - seg[:-off]) / (off * dx) * 100.0
    return float(diffs.max())


def extract_climbs(dist, ele, scales, grade, min_length_km=0.0, min_grade_pct=3, min_score=40.0, overlap_thresh=0):
    """
    Non-max suppression over every (scale, position) cell whose grade
    clears `min_grade_pct`: score each candidate climb, repeatedly keep
    the best-scoring one still standing, and suppress weaker candidates
    that overlap it by more than `overlap_thresh` of their own length.
    Returns a list of dicts, sorted by start position.
    """
    dx = dist[1] - dist[0]
    s_idx, x_idx = np.nonzero(grade >= min_grade_pct)
    if len(s_idx) == 0:
        return []

    length_km = scales[s_idx] / 1000.0
    grade_pct = grade[s_idx, x_idx]
    score = length_km * grade_pct ** 2  # steepness-weighted heuristic, tunable

    starts = x_idx * dx
    ends = starts + scales[s_idx]

    order = np.argsort(-score)
    starts, ends, grade_pct, score = starts[order], ends[order], grade_pct[order], score[order]
    active = np.ones(len(starts), dtype=bool)

    climbs = []
    for i in range(len(starts)):
        if not active[i]:
            continue
        if score[i] < min_score:
            break  # sorted descending: nothing after this is strong enough either
        s0, e0 = starts[i], ends[i]

        if (e0 - s0) / 1000 < min_length_km:
            break

        i0, i1 = int(s0 / dx), int(e0 / dx)
        climbs.append({
            "start_km": s0 / 1000, "end_km": e0 / 1000, 
            # "start_dist_to_end_km": max(length_km - s0 / 1000, 0), "end_dist_to_end_km": max(length_km - e0 / 1000, 0),
            "length_km": (e0 - s0) / 1000,
            "avg_grade_pct": grade_pct[i], "max_grade_pct": steepest_subwindow(ele, dx, i0, i1),
            "elev_gain_m": grade_pct[i] / 100 * (e0 - s0), "score": score[i],
            "category": classify(score[i]),
        })
        overlap = np.clip(np.minimum(ends, e0) - np.maximum(starts, s0), 0, None)
        frac = overlap / np.minimum(ends - starts, e0 - s0)
        active &= ~(frac > overlap_thresh)

    return sorted(climbs, key=lambda c: c["start_km"])


# ----------------------------------------------------------------------
# Visualization
# ----------------------------------------------------------------------

def plot_profile(dist, ele, climbs, title="Elevation profile with detected climbs", save_path=None):
    """Elevation profile with each detected climb shaded/labeled by category."""
    km = dist / 1000.0
    fig, ax = plt.subplots(figsize=(16, 5))
    ax.plot(km, ele, color="#333333", lw=1.1, zorder=3)
    ax.fill_between(km, ele, ele.min() - 20, color="#dddddd", zorder=1)

    for c in climbs:
        color = CAT_COLORS[c["category"]]
        ax.axvspan(c["start_km"], c["end_km"], color=color, alpha=0.35, zorder=2)
        mid = (c["start_km"] + c["end_km"]) / 2
        y = np.interp(mid, km, ele)
        ax.annotate(f"Cat.{c['category']}\n{c['avg_grade_pct']:.1f}%", xy=(mid, y),
                    xytext=(mid, y + 60), ha="center", fontsize=8, color=color,
                    fontweight="bold", arrowprops=dict(arrowstyle="-", color=color, lw=0.8))

    ax.set_xlabel("Distance (km)"); ax.set_ylabel("Elevation (m)"); ax.set_title(title)
    ax.set_xlim(km.min(), km.max()); ax.set_ylim(ele.min() - 20, ele.max() + 150)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_scalogram(dist, scales, grade, climbs, title="Asymmetric climb scalogram", save_path=None):
    """The 2D (scale x position) matrix, with accepted climbs overlaid as bars."""
    fig, ax = plt.subplots(figsize=(16, 6))
    X, Y = dist / 1000.0, scales / 1000.0
    norm = TwoSlopeNorm(vmin=np.nanmin(grade), vcenter=0, vmax=np.nanmax(grade))
    pcm = ax.pcolormesh(X, Y, grade, shading="auto", cmap="RdBu_r", norm=norm)
    ax.set_yscale("log")
    ax.set_xlabel("Distance (km)"); ax.set_ylabel("Scale s = climb-window length (km, log)")
    ax.set_title(f"{title}   M(s,x) = 100 * (ele[x+s] - ele[x]) / s")
    fig.colorbar(pcm, ax=ax, label="Forward-looking average grade (%)")

    for c in climbs:
        color = CAT_COLORS[c["category"]]
        y = c["length_km"]
        ax.plot([c["start_km"], c["end_km"]], [y, y], color=color, lw=2.5, solid_capstyle="butt")

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def print_climbs(climbs):
    print(f"{'start_km':>9} {'end_km':>8} {'len_km':>7} {'gain_m':>7} {'avg%':>6} {'max%':>6} {'score':>7} {'cat':>4}")
    for c in climbs:
        print(f"{c['start_km']:9.2f} {c['end_km']:8.2f} {c['length_km']:7.2f} {c['elev_gain_m']:7.0f} "
              f"{c['avg_grade_pct']:6.1f} {c['max_grade_pct']:6.1f} {c['score']:7.1f} {c['category']:>4}")


# ----------------------------------------------------------------------
# Example run
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    gpx_path = sys.argv[1] if len(sys.argv) > 1 else "../cycling-prediction/datasets/gpx_files/gpx_before_dem/2017 Giro d'Italia Stage 19.gpx"

    dist, ele = load_profile(gpx_path)
    scales, grade = climb_scalogram(dist, ele)
    climbs = extract_climbs(dist, ele, scales, grade)

    print_climbs(climbs)
    print(climbs)
    plot_profile(dist, ele, climbs, save_path="fig1_profile.png")
    plot_scalogram(dist, scales, grade, climbs, save_path="fig2_scalogram.png")