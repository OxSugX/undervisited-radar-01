# Undervisited Radar

A breakout forecaster for Roblox game snapshots. It reads one snapshot
(`{"snapshot_date": ..., "games": [...]}`) from `/input/<id>.in` and writes
a ranked list of at most 10 game ids to `/output/<id>.out`: the eligible
games (under 25,000 total visits) most likely to pass 100,000 visits within
the following 30 days, likeliest first. An empty list means the week looks
dead and nothing is expected to break out.

## How it ranks

1. **Spike cleaning.** A day more than 3x the median of the recent clean
   days is a one-day spike, not a trend, and is dropped.
2. **Forward estimate.** For games with 6+ clean days, log(daily visits) is
   fitted against day index. Forward 30-day visits are estimated as
   `base * 27 * exp(11 * slope) * quality`, where `base` is the mean of the
   last 3 clean days and `quality` comes from favorites share and session
   length (staying power). Games with only 3–5 clean days get no slope
   credit — a short ramp is the launch itself — and games with 1–2 days use
   a prior forward multiple of 25.
3. **High-rate cap.** A recent daily rate above 1500 is capped there and
   penalised: in the practice data no game above that rate ever broke out.
4. **Probability.** Each game's breakout probability comes from a lognormal
   model around its estimate (wider spread for shorter histories). Picks
   are ranked by probability and kept only when it is at least 0.25.
5. **Dead weeks.** When the median game's log-slope is at most −0.0135 and
   the median last-week / first-week daily total is at most 0.94, the whole
   platform is drifting down, so the answer is an empty list.

All constants were fitted on the 12 public practice snapshots. Dev scores
with the kit checker: ex1 1.00, p01–p12 0.61 / 0.61 / 0.77 / 0.65 / 0.64 /
0.62 / 0.78 / 0.87 / 0.76 / 1.00 / 1.00 / 1.00 (bar 0.40, ex1 bar 1.00).

## Running

```sh
python3 main.py
```

The program reads the single `*.in` file in `/input` and writes
`/output/<same id>.out`. It reads no stdin and writes no answer to stdout.
Python 3.13, standard library only (`json`, `math`, `os`, `statistics`),
no network, no randomness — two runs produce identical bytes. A case runs
in about 0.1 s.
