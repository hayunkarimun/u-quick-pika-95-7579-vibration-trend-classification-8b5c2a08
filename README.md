# Tremor Trace

[![bounty](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hayunkarimun/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/hayunkarimun/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

Classify the trend of an irregularly sampled vibration series and estimate
when its baseline changed: `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`.

## Run

`main.py` (Python 3.13, standard library only) reads a UTF-8 JSON line
(`{"timestamps": [...], "values": [...]}`) from each `.in` file in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"label": ...,
"onset_time": ...}` to the matching `.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`).

## Method

Working in log-amplitude:

1. **Floor split** — inactive readings form a low cluster separated from
   the active readings by the widest gap in the sorted log-amplitudes
   (when that gap is at least 0.30 dex). They are excluded before any
   counting, per the brief's insufficient-data rules.
2. **Glitch removal** — a reading is dropped only when it sits far from
   the medians of its neighbours on *both* sides, so real steps and
   recurring low operating levels survive.
3. **Insufficient data** — fewer than 15 active readings, an active span
   under 14 days, or a clear departure confined to the last few readings
   (rule C) all yield `insufficient_data`.
4. **Upper-level tracking** — readings are binned to about a day and each
   bin's 75th percentile of log-amplitude is tracked. That upper level
   follows the operating baseline through recurring low levels, daily
   cycles and dense bursts.
5. **Spike** — an elevated run of bins that later recovers toward the
   baseline is a `spike_recovery`.
6. **Kink** — otherwise a two-line segmented regression finds where the
   upper level departs. Among near-best fits, the earliest split whose
   level shift is at least 90% of the best is the onset. A post-kink
   segment that keeps climbing is a `sustained_rise`; a flat one is a
   `step_stable`. No shift of at least 0.07 dex means `no_change`.

Local check: 8/8 public examples pass the kit's checker, deterministic
across runs, ~0.03 s per case.
