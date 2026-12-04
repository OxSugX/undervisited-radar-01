"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads the single snapshot file in /input, writes a ranked list of at most
10 eligible game ids (visits < 25000) to /output/<same id>.out.

Method (fitted on the 12 public practice snapshots):
  * One-day spikes are removed: a day more than 3x the median of the recent
    clean days is a spike, not a trend.
  * For games with 6+ clean days, fit log(daily visits) against day index.
    Forward 30-day visits are estimated as
        base * 27 * exp(11 * slope) * quality
    where base is the mean of the last 3 clean days. The exponential form
    comes from the practice data: median forward/base is ~29 at slope 0 and
    roughly doubles every +0.06 of log-slope.
  * Games with only 3-5 clean days get no slope credit (a short ramp is the
    launch itself, not sustained growth); games with 1-2 days use a prior
    forward multiple of 25.
  * Quality (favorites share and session length) multiplies the estimate:
    high favorites / long sessions keep growing longer, low ones fade.
  * A game with a recent daily rate above 1500 is capped there and penalised:
    in the practice data no game above that rate ever broke out (a huge rate
    on a small total is a spike or a launch-day flare, not a base).
  * Each game's breakout probability comes from a lognormal model around its
    estimate (wider spread for shorter histories). Picks are ranked by that
    probability and kept only when it is at least 0.25.
  * Dead weeks are detected from the snapshot itself: when the median
    log-slope across all games is at most -0.0135 and the median
    last-week / first-week daily total is at most 0.94, the whole platform
    is drifting down and nothing breaks out, so the answer is empty.
    One exception: if any eligible game has a breakout probability of at
    least 0.70, the gate does not fire — a strong individual grower can
    break out even in a down week. On the practice dead weeks the highest
    single-game probability is 0.62, so they still come out empty.

Standard library only. Deterministic: no randomness, no hash() ordering.
"""

import json
import math
import os
import statistics

INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
# The harness passes the case dirs via MAKEFUN_INPUT_DIR /
# MAKEFUN_OUTPUT_DIR under the process driver; the absolute
# /input and /output paths are the fallback for the sandbox mounts.

ELIGIBLE_MAX_VISITS = 25000
BREAKOUT_TARGET = 100000
MAX_PICKS = 10

# Fitted constants (see module docstring).
RATIO_BASE = 27.0        # forward multiple at zero log-slope
SLOPE_COEF = 11.0        # log-forward gain per unit of log-slope
MID_RATIO = 29.0         # forward multiple for 3-5 clean days
NEW_RATIO = 25.0         # prior forward multiple for 1-2 clean days
SIG_EST = 0.76           # log-spread, 6+ clean days
SIG_MID = 1.15           # log-spread, 3-5 clean days
SIG_NEW = 0.90           # log-spread, 1-2 clean days
BASE_CAP = 1500.0        # recent daily rate above this is not a real base
HIGH_BASE_PENALTY = 0.5  # extra discount when the rate exceeds BASE_CAP
QUALITY_STRENGTH = 1.5   # how much favorites/session move the estimate
PICK_MIN = 0.25          # minimum breakout probability to list a game
DEAD_SLOPE = -0.0135     # median log-slope at or below this => dead week
DEAD_RATIO = 0.94        # median last7/first7 at or below this => dead week
DEAD_OVERRIDE_MIN = 0.70 # a game this likely overrides the dead-week gate
SPIKE_FACTOR = 3.0       # a day this far above the recent median is a spike


def clean_series(daily):
    """Drop one-day spikes. A day > SPIKE_FACTOR x the median of the last
    five clean days is skipped and does not update the baseline."""
    clean = []
    recent = []
    for i, v in enumerate(daily):
        if v <= 0:
            continue
        if recent:
            med = statistics.median(recent)
            if v > SPIKE_FACTOR * max(med, 1):
                continue
        clean.append((i, v))
        recent.append(v)
        if len(recent) > 5:
            recent.pop(0)
    return clean


def log_slope(points):
    """Slope of log(value) against day index for clean (index, value) points."""
    if len(points) < 3:
        return 0.0
    idx = [p[0] for p in points]
    vals = [math.log(p[1]) for p in points]
    n = len(points)
    mean_i = sum(idx) / n
    mean_v = sum(vals) / n
    den = sum((i - mean_i) ** 2 for i in idx)
    if den == 0:
        return 0.0
    return sum((i - mean_i) * (v - mean_v) for i, v in zip(idx, vals)) / den


def quality(fav_share, session_min):
    """Staying-power multiplier from favorites share and session length."""
    q_fav = 0.86 + 0.30 * min(max((fav_share - 0.03) / 0.05, 0.0), 1.0)
    q_sess = 0.83 + 0.33 * min(max((session_min - 8.0) / 8.0, 0.0), 1.0)
    q = q_fav * q_sess
    return 1.0 + (q - 1.0) * QUALITY_STRENGTH


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def breakout_probability(game):
    """Return (probability, projected total visits) for this eligible game
    reaching 100,000 visits in 30 days. The projection is the lognormal
    mean of the forward estimate; it is also the tie-break when two games
    have the same breakout probability."""
    visits = game["visits"]
    headroom = BREAKOUT_TARGET - visits
    if headroom <= 0:
        return 0.0, visits
    fav_share = game["favorites"] / visits if visits > 0 else 0.0
    q = quality(fav_share, game["avg_session_min"])
    points = clean_series(game["daily_visits"])
    n = len(points)
    if n == 0:
        return 0.0, visits
    values = [v for _, v in points]
    if n >= 6:
        slope = log_slope(points)
        slope = slope * n / (n + 1.0)
        slope = min(max(slope, -0.15), 0.30)
        base = sum(values[-3:]) / len(values[-3:])
        ratio = RATIO_BASE
        sigma = SIG_EST
        log_forward = math.log(max(min(base, BASE_CAP), 1.0)) + math.log(ratio)
        log_forward += SLOPE_COEF * slope
    elif n >= 3:
        # A 3-5 day ramp is the launch itself; give it no slope credit.
        base = sum(values[-3:]) / len(values[-3:])
        log_forward = math.log(max(min(base, BASE_CAP), 1.0)) + math.log(MID_RATIO)
        sigma = SIG_MID
    else:
        # 1-2 days of history: use the last day and a prior multiple.
        base = values[-1]
        if fav_share < 0.04 and game["avg_session_min"] < 12:
            q *= 0.3
        log_forward = math.log(max(min(base, BASE_CAP), 1.0)) + math.log(NEW_RATIO)
        sigma = SIG_NEW
    if base > BASE_CAP:
        q *= HIGH_BASE_PENALTY
    log_forward += math.log(q)
    z = (math.log(headroom) - log_forward) / sigma
    probability = 1.0 - norm_cdf(z)
    projected = visits + math.exp(log_forward + sigma * sigma / 2.0)
    return probability, projected


def week_is_dead(games):
    """True when the whole platform is drifting down: the median game's
    log-slope is deeply negative and its last week is well below its first."""
    slopes = []
    ratios = []
    for game in games:
        daily = game["daily_visits"]
        points = [(i, v) for i, v in enumerate(daily) if v > 0]
        slopes.append(log_slope(points))
        first = sum(daily[:7]) / 7.0
        last = sum(daily[-7:]) / 7.0
        ratios.append(last / first if first > 0 else 1.0)
    if not slopes:
        return False
    return (statistics.median(slopes) <= DEAD_SLOPE
            and statistics.median(ratios) <= DEAD_RATIO)


def rank_snapshot(snapshot):
    games = snapshot["games"]
    scored = []
    for game in games:
        if game["visits"] >= ELIGIBLE_MAX_VISITS:
            continue
        p, projected = breakout_probability(game)
        scored.append((p, projected, game["id"]))
    # Score first, gate second: a game with a high breakout probability
    # overrides the dead-week gate, so a strong grower is never lost to a
    # platform-wide down week. With no such game, the gate applies as before.
    if scored and max(p for p, _, _ in scored) < DEAD_OVERRIDE_MIN \
            and week_is_dead(games):
        return []
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [gid for p, _, gid in scored if p >= PICK_MIN][:MAX_PICKS]


def main():
    inputs = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".in"))
    if not inputs:
        return
    name = inputs[0]
    with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8-sig") as fh:
        snapshot = json.load(fh)
    ranked = rank_snapshot(snapshot)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(OUTPUT_DIR, out_name), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
