# Example: Apple M3 Pro + Qwen2.5-0.5B 4-bit

This directory contains artifacts from a real local MLX benchmark run:

- machine class: Apple M3 Pro MacBook
- proposer: `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
- local SUT: `mlx-community/Qwen2.5-0.5B-Instruct-4bit`
- grid: `4x4`
- active tile: `2x2`
- rounds per side: `100`

Interpretation caveats:

- this is a single-run example, not a replicated benchmark
- the trace uses cumulative `round_wall_time`, so it includes evaluation and replay, not only proposal generation
- the bundled trace was generated before the repo started preloading MLX backends before timing, so it is illustrative rather than a clean final number

Illustrative totals from the saved trace:

- `naive`: `1669.7104s`
- `shared_prefix`: `1221.6728s`
- end-to-end speedup: `1.3667x`
- wall-clock reduction: `26.83%`

Environment used for the example:

- `python==3.12.2`
- `mlx==0.31.1`
- `mlx-lm==0.31.1`
- `Pillow==12.1.1`

Files:

- `naive-vs-shared_prefix-100r-10fps.mp4`
  - side-by-side animation, accelerated playback, naive given one extra completed round
- `naive-vs-shared_prefix-100r-trace.json`
  - raw saved snapshots for both modes
- `final-frame.png`
  - last frame of the accelerated cutoff animation
