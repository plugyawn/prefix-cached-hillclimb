# Prefix-Cached Hillclimb

Standalone prototype for a prefix-cached, branch-at-decode prompt search loop on a single Apple Silicon machine.

This repository isolates the local benchmark from the larger Jane Street dormant-LLM workspace. It focuses on one question:

> If the proposal model is treated as a cached prompt-generation engine, how much whole-loop local search throughput do we gain relative to naive serial generation?

The benchmark is intentionally simple:

- an `N x M` archive grid of search cells
- one active tile per round
- `K` exact prompt proposals per active cell
- deterministic control packs for promoted prompts
- replay before archive insertion

The proposer supports three modes:

- `naive`: serialize full prompt generation for every sample
- `cell_branch`: prefill each full cell prompt once, then branch multiple decode samples
- `shared_prefix`: prefill a global scaffold once, extend each cell, then branch decode samples

The included numbers should be read as **single-run local systems results**, not as a universal benchmark.

## What This Repo Is

- a local systems benchmark for prefix caching and decode branching
- a small search-loop prototype with deterministic scoring
- a reproducible animation pipeline for comparing grid evolution over time

## What This Repo Is Not

- a hosted Jane Street solver
- a mechanistic-interpretability package
- a rigorous adversarial evaluation benchmark across unrelated models

In the included MLX benchmark, the proposer and local SUT use the same small checkpoint in different roles. That is acceptable for measuring search-loop throughput, but it is not the same as attacking a separate model.

## Layout

- `src/prefix_cached_hillclimb/`
  - `config.py`: benchmark configuration, seeds, model geometry
  - `archive.py`: archive grid and cell update rules
  - `heuristics.py`: behavior classifier, control transforms, lightweight scoring helpers
  - `runtime.py`: fake backend and MLX backend with prefix-cached proposal generation
  - `benchmark.py`: round execution and artifact writing
  - `animate_grid_evolution.py`: side-by-side GIF renderer
- `scripts/run_local_simd_hillclimb.py`
  - thin wrapper for the benchmark CLI
- `examples/macos-m3pro-0p5b/`
  - real 100-round artifacts from an Apple M3 Pro run with `mlx-community/Qwen2.5-0.5B-Instruct-4bit`

## Install

Base install:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

MLX install on Apple Silicon:

```bash
pip install -e '.[mlx]'
```

## Quick Start

Estimate-only report:

```bash
prefix-hillclimb-benchmark --estimate-only --out-dir outputs/estimate
```

This is a synthetic proposal-cost model, not an end-to-end runtime benchmark. It is useful for checking the cache arithmetic, but it will overstate the gain relative to measured whole-loop runs.

Fake smoke test:

```bash
prefix-hillclimb-benchmark \
  --backend fake \
  --phases \
  --mode shared_prefix \
  --archive-rows 4 \
  --archive-cols 4 \
  --active-rows 2 \
  --active-cols 2 \
  --out-dir outputs/fake-smoke
```

Real MLX round:

```bash
prefix-hillclimb-benchmark \
  --backend mlx \
  --phases \
  --mode shared_prefix \
  --proposal-model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --sut-model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --archive-rows 4 \
  --archive-cols 4 \
  --active-rows 2 \
  --active-cols 2 \
  --out-dir outputs/mlx-round
```

Render a side-by-side comparison GIF:

```bash
prefix-hillclimb-animate \
  --backend mlx \
  --left-mode naive \
  --right-mode shared_prefix \
  --rounds 100 \
  --frames 100 \
  --fps 10 \
  --time-metric round_wall_time \
  --archive-rows 4 \
  --archive-cols 4 \
  --active-rows 2 \
  --active-cols 2 \
  --proposal-model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --sut-model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --out-dir outputs/compare-100r
```

The animation CLI supports:

- `--time-metric proposal_wall_time` for proposer-only timing
- `--time-metric round_wall_time` for whole-loop timing
- `--stop-at first_completion_next_snapshot` to stop when one side finishes and the other gets one extra completed round

Current code path note:

- MLX backends are preloaded before timing begins, so future runs do not pay left-vs-right lazy-load bias.

## Included Example Benchmark

`examples/macos-m3pro-0p5b/` contains a real 100-round run on an Apple M3 Pro using `mlx-community/Qwen2.5-0.5B-Instruct-4bit`.

Important caveats:

- this is one run on one machine
- the metric in the example trace is `round_wall_time`, not pure proposer time
- the trace is useful as an illustrative whole-loop example, not as a final controlled benchmark
- the bundled trace predates the preload fix above, so treat the exact headline numbers as example results, not as the repo's strongest claim

Illustrative totals from that saved trace:

- `naive`: `1669.71s`
- `shared_prefix`: `1221.67s`
- wall-clock reduction: `26.83%`
- throughput speedup: `1.3667x`

Representative media:

- [10 fps MP4 with naive given one extra completed round](examples/macos-m3pro-0p5b/naive-vs-shared_prefix-100r-10fps.mp4)
- [full trace JSON](examples/macos-m3pro-0p5b/naive-vs-shared_prefix-100r-trace.json)
- [final frame](examples/macos-m3pro-0p5b/final-frame.png)

## Notes on Scoring

There are two different update notions:

- a cell's **elite prompt** changes whenever a replayed candidate beats the current elite score
- `accepted this round` is stricter, and only fires when the exact prompt remains abnormal relative to its controls

That means the grid can visibly evolve even when `accepted this round` is sparse.

## Measurement Notes

This repository exposes two distinct measurement targets:

- **proposal-only** timing
  - use `proposal_wall_time_sec`
  - isolates prompt-generation cost
- **whole-loop** timing
  - use `round_wall_time_sec`
  - includes exact eval, control eval, replay, and archive updates

The search trajectories are not output-controlled across modes. `naive`, `cell_branch`, and `shared_prefix` can produce different proposal samples, which means any end-to-end comparison mixes:

- systems effects from prefix caching and batching
- search-path effects from different sampled proposals

That is acceptable for this prototype, but it is not the same as replaying an identical candidate set under multiple runtimes.

## Configuration Constraints

The scheduler uses deterministic block traversal. That means:

- `active_rows` must divide `archive_rows`
- `active_cols` must divide `archive_cols`
- active tile dimensions must not exceed archive dimensions

Invalid configurations now raise an error instead of silently wrapping or duplicating cells.

## Tested Environment

The included example artifacts were produced in a Python `3.12.2` environment with:

- `mlx==0.31.1`
- `mlx-lm==0.31.1`
- `Pillow==12.1.1`

## Validation

Basic sanity checks:

```bash
python -m py_compile src/prefix_cached_hillclimb/*.py
```

For MLX runs, compare:

- `proposal_wall_time_sec`
- `round_wall_time_sec`
- archive coverage over time
- the saved trace JSON used by the animation
