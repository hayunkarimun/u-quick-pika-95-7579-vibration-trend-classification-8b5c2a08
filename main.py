"""Tremor Trace: classify the trend of an irregular vibration series.

Method (own design, log-amplitude domain):
  * Split off the low "floor" cluster of inactive readings by the largest
    gap in the sorted log-amplitudes, when that gap is wide enough.
  * Drop isolated glitches: a reading far from the medians of the readings
    on BOTH sides of it, in the same direction.
  * Apply the brief's insufficient-data rules on the active readings.
  * Bin the cleaned series (about a day per bin) and track each bin's
    75th percentile of log-amplitude.  That upper level follows the
    operating baseline through recurring low levels, daily cycles and
    dense bursts, while a floor cluster is already excluded.
  * Spike: an elevated run of bins that later recovers toward baseline.
  * Otherwise a two-line (segmented) regression finds the kink where the
    upper level departs; a post-kink segment that keeps climbing is a
    sustained rise, a flat one a step.  A departure confined to the last
    few readings is rule C (insufficient data).
Only the Python standard library is used.
"""

import json
import math
import os
import statistics
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(xs):
    return statistics.median(xs)


def pct75(xs):
    s = sorted(xs)
    return s[int(0.75 * (len(s) - 1))]


def floor_split(ys):
    """Log-value threshold; readings below it are floor (inactive).

    The floor cluster is separated from the active cluster by the widest
    gap in the sorted log values, provided the gap is at least 0.30 dex
    (about a factor 2).  A smooth trend or a daily cycle has no such gap.
    """
    s = sorted(ys)
    n = len(s)
    best_gap = 0.0
    best_i = -1
    for i in range(1, n - 1):
        g = s[i] - s[i - 1]
        if g > best_gap:
            best_gap = g
            best_i = i
    if best_i >= 2 and best_gap >= 0.30:
        return (s[best_i - 1] + s[best_i]) / 2.0
    return None


def deglitch(ts, ys):
    """Keep indices that are not isolated outliers.

    A reading is a glitch only when it sits far (over 0.55 dex) from the
    median of its three neighbours on the left AND from the median of its
    three neighbours on the right, in the same direction.  Readings at a
    real step, or a recurring low operating level, fail one side and stay.
    """
    n = len(ys)
    keep = []
    for i in range(n):
        left = [ys[j] for j in range(max(0, i - 3), i)]
        right = [ys[j] for j in range(i + 1, min(n, i + 4))]
        drop = False
        if len(left) >= 2 and len(right) >= 2:
            dl = ys[i] - med(left)
            dr = ys[i] - med(right)
            if dl * dr > 0 and abs(dl) > 0.55 and abs(dr) > 0.55:
                drop = True
        if not drop:
            keep.append(i)
    return keep


def make_bins(ts, ys, span):
    """Bins of ~1 day; per bin (centre, p75 log, median log, first_t,
    last_t, count).  At most ~200 bins, so later scans stay fast."""
    if span <= 0:
        span = 1.0
    w = max(1.0, span / 200.0)
    buckets = {}
    for t, y in zip(ts, ys):
        b = int((t - ts[0]) // w)
        buckets.setdefault(b, []).append((t, y))
    out = []
    for b in sorted(buckets):
        pts = buckets[b]
        tt = [p[0] for p in pts]
        yy = [p[1] for p in pts]
        out.append((med(tt), pct75(yy), med(yy),
                    min(tt), max(tt), len(pts)))
    return out


def seg_sse(pref, a, b):
    """SSE of the least-squares line over bins [a, b).  pref holds the
    prefix sums (n, t, y, tt, ty, yy) of bin centres and p75 values."""
    n, st, sy, stt, sty, syy = (pref[k][b] - pref[k][a] for k in range(6))
    if n <= 1:
        return 0.0
    den = n * stt - st * st
    if den <= 1e-12:
        return max(0.0, syy - sy * sy / n)
    slope = (n * sty - st * sy) / den
    inter = (sy - slope * st) / n
    return max(0.0, syy - inter * sy - slope * sty)


def classify(ts, vs):
    n = len(ts)
    ys = [math.log10(v) for v in vs]
    # --- floor (inactive) readings -------------------------------------
    thr = floor_split(ys)
    act = [i for i in range(n) if thr is None or ys[i] >= thr]
    if len(act) < 15:
        return "insufficient_data", None
    ats = [ts[i] for i in act]
    if ats[-1] - ats[0] < 14.0:
        return "insufficient_data", None
    ays = [ys[i] for i in act]

    # --- glitches (kept for the span/count rules above) ----------------
    keep = deglitch(ats, ays)
    if len(keep) >= 15:
        gts = [ats[i] for i in keep]
        gys = [ays[i] for i in keep]
    else:
        gts, gys = ats, ays
    span = gts[-1] - gts[0]
    bins = make_bins(gts, gys, span)
    B = len(bins)
    if B < 6:
        return "no_change", None
    centres = [b[0] for b in bins]
    vals = [b[1] for b in bins]  # bin p75 of log-amplitude
    pref = [[0.0] for _ in range(6)]
    for c, v in zip(centres, vals):
        row = [1.0, c, v, c * c, c * v, v * v]
        for k in range(6):
            pref[k].append(pref[k][-1] + row[k])

    def seg_mean(a, b):
        return sum(vals[a:b]) / (b - a) if b > a else 0.0

    def bin_onset(bi):
        first_t = bins[bi][3]
        prev = [t for t in gts if t < first_t]
        if not prev:
            return first_t
        return (prev[-1] + first_t) / 2.0

    def confirm(on_t):
        """The brief's confirmation counts/spans around an onset."""
        pre_raw = [t for t in ats if t < on_t]
        post_raw = [t for t in ats if t >= on_t]
        ok = (len(pre_raw) >= 6 and len(post_raw) >= 7 and
              len(pre_raw) > 1 and len(post_raw) > 1 and
              pre_raw[-1] - pre_raw[0] >= 10.0 and
              post_raw[-1] - post_raw[0] >= 14.0)
        return ok, len(post_raw)

    # --- spike: an elevated window that later recovers -----------------
    spike = None  # (elevation, onset_bin)
    for a in range(3, B - 4):
        if centres[a] - centres[0] < 5.0:
            continue
        base = seg_mean(0, a)
        for b in range(a + 2, B - 2):
            if centres[b - 1] - centres[a] < 1.5:
                continue
            if centres[b - 1] - centres[a] > 60.0:
                break
            win = seg_mean(a, b)
            elev = win - base
            if elev < 0.19:
                continue
            if centres[-1] - centres[b] < 4.0:
                continue
            rec = seg_mean(b, B)
            if rec - base > 0.15 or win - rec < 0.12:
                continue
            raw_n = sum(bins[j][5] for j in range(a, b))
            raw_span = bins[b - 1][4] - bins[a][3]
            if raw_n < 5 or raw_span < 2.0:
                continue
            if spike is None or elev > spike[0]:
                spike = (elev, a)
    if spike is not None:
        return "spike_recovery", bin_onset(spike[1])

    # --- kink: two-line segmented regression on the upper level --------
    # Among splits whose fit is nearly as good as the best, take the
    # EARLIEST one whose level shift is at least 90% of the best shift
    # among them.  A pure-SSE kink lands late on a gradual rise (the
    # pre-line absorbs the slow start); the earliest near-best kink
    # lands on the true departure, while the 90% bar keeps slow drift
    # and operating-level blocks from pulling it earlier still.
    cands = []
    cum = [0]
    for b in bins:
        cum.append(cum[-1] + b[5])
    for s in range(3, B - 3):
        if bins[s - 1][4] - bins[0][3] < 10.0:
            continue
        if bins[-1][4] - bins[s][3] < 14.0:
            continue
        if cum[s] < 6 or cum[B] - cum[s] < 7:
            continue
        sse = seg_sse(pref, 0, s) + seg_sse(pref, s, B)
        cands.append((sse, s))
    if cands:
        min_sse = min(c[0] for c in cands)
        near = [c for c in cands if c[0] <= 1.15 * min_sse]
        shifts = {s: seg_mean(s, B) - seg_mean(0, s) for _e, s in near}
        best_shift = max(shifts.values())
        s = min(s for _e, s in near if shifts[s] >= 0.90 * best_shift)
        shift = shifts[s]
        if shift >= 0.07:
            pre_med = med(vals[:s])
            post = vals[s:]
            k = max(1, len(post) // 3)
            early = med(post[:k])
            late = med(post[-k:])
            post_span = centres[-1] - centres[s]
            m_t = sum(centres[s:]) / len(post)
            m_v = sum(post) / len(post)
            num = sum((centres[j] - m_t) * (vals[j] - m_v)
                      for j in range(s, B))
            den = sum((centres[j] - m_t) ** 2 for j in range(s, B))
            slope = num / den if den > 0 else 0.0
            rise = (late - early >= 0.12 and slope > 0.001) or \
                (slope * post_span >= 0.12 and late - pre_med >= 0.20)
            on_t = bin_onset(s)
            ok, post_n = confirm(on_t)
            if ok:
                return ("sustained_rise" if rise else "step_stable"), on_t
            if post_n <= 5:
                return "insufficient_data", None
            return "no_change", None

    # --- rule C: a clear departure only in the last few readings -------
    for tail_n in (2, 3, 4, 5):
        if len(gys) <= tail_n + 10:
            break
        tail = gys[-tail_n:]
        prior = gys[:-tail_n]
        if med(tail) - med(prior) < 0.18:
            continue
        if med(gys[-tail_n - 6:-tail_n]) - med(gys[:max(1, len(gys) // 3)]) > 0.08:
            continue
        first_tail_t = gts[-tail_n]
        pre_idx = [i for i, t in enumerate(ats) if t < first_tail_t]
        if not pre_idx:
            continue
        last_pre_t = ats[pre_idx[-1]]
        first_tail_a = min(t for t in ats if t >= first_tail_t)
        mid = (last_pre_t + first_tail_a) / 2.0
        if ats[-1] - mid < 7.0:
            return "insufficient_data", None
        return "insufficient_data", None
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = []
    if os.path.isdir(in_dir):
        files = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    if not files and len(sys.argv) > 1:
        files = [os.path.basename(sys.argv[1])]
        in_dir = os.path.dirname(os.path.abspath(sys.argv[1])) or "."
    os.makedirs(out_dir, exist_ok=True)
    for name in files:
        stem = name[:-3]
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = classify(data["timestamps"], data["values"])
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
