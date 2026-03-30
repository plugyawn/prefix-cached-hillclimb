from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from .archive import ArchiveGrid
from .benchmark import build_config, estimate_speedups, make_backends, preload_backends, run_round


@dataclass
class ModeSnapshot:
    round_index: int
    cumulative_time: float
    active_cells: list[str]
    accepted_cells: list[str]
    promoted_prompts: list[str]
    visit_counts: dict[str, int]
    elite_scores: dict[str, float]
    elite_prompts: dict[str, str]
    archive_coverage: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "cumulative_time": self.cumulative_time,
            "active_cells": self.active_cells,
            "accepted_cells": self.accepted_cells,
            "promoted_prompts": self.promoted_prompts,
            "visit_counts": self.visit_counts,
            "elite_scores": self.elite_scores,
            "elite_prompts": self.elite_prompts,
            "archive_coverage": self.archive_coverage,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fake", "mlx"), default="fake")
    parser.add_argument("--left-mode", choices=("naive", "cell_branch", "shared_prefix"), default="naive")
    parser.add_argument("--right-mode", choices=("naive", "cell_branch", "shared_prefix"), default="shared_prefix")
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--frames", type=int, default=28)
    parser.add_argument("--fps", type=int, default=2)
    parser.add_argument("--time-metric", choices=("estimate", "proposal_wall_time", "round_wall_time", "logical_prefix_bytes"), default="estimate")
    parser.add_argument(
        "--stop-at",
        choices=("max_completion", "first_completion", "first_completion_next_snapshot"),
        default="max_completion",
    )
    parser.add_argument("--time-exponent", type=float, default=1.0)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--proposal-model", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    parser.add_argument("--sut-model", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    parser.add_argument("--branches-per-cell", type=int, default=4)
    parser.add_argument("--promoted-exacts", type=int, default=6)
    parser.add_argument("--replay-count", type=int, default=2)
    parser.add_argument("--archive-rows", type=int, default=4)
    parser.add_argument("--archive-cols", type=int, default=4)
    parser.add_argument("--active-rows", type=int, default=2)
    parser.add_argument("--active-cols", type=int, default=2)
    parser.add_argument("--seed", type=int, default=13)
    return parser.parse_args()


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    ]
    for candidate in candidates:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def duration_for_mode(time_metric: str, mode: str, round_artifacts: dict[str, Any], estimate_payload: dict[str, Any]) -> float:
    if time_metric == "estimate":
        relative = estimate_payload["relative_cost"]
        naive = max(relative["naive"], 1e-9)
        return relative[mode] / naive
    proposal_metrics = round_artifacts["proposal_metrics"]
    if time_metric == "proposal_wall_time":
        return float(proposal_metrics["wall_time_sec"])
    if time_metric == "round_wall_time":
        return float(round_artifacts["timing_metrics"]["round_wall_time_sec"])
    if time_metric == "logical_prefix_bytes":
        return float(proposal_metrics["logical_prefix_bytes"])
    raise ValueError(f"Unsupported time metric: {time_metric}")


def simulate_mode(mode: str, args: argparse.Namespace, proposer_backend=None, sut_backend=None) -> dict[str, Any]:
    config = build_config(args)
    archive = ArchiveGrid.initialize(config)
    proposer, sut = (proposer_backend, sut_backend) if proposer_backend and sut_backend else make_backends(config, args.backend)
    estimate_payload = estimate_speedups(config)

    visit_counts = {cell_id: 0 for cell_id in archive.cells}
    best_seen_scores = {cell_id: 0.0 for cell_id in archive.cells}
    best_seen_prompts = {cell_id: "" for cell_id in archive.cells}
    cumulative = 0.0
    snapshots: list[ModeSnapshot] = [
        ModeSnapshot(
            round_index=-1,
            cumulative_time=0.0,
            active_cells=[],
            accepted_cells=[],
            promoted_prompts=[],
            visit_counts=dict(visit_counts),
            elite_scores=dict(best_seen_scores),
            elite_prompts=dict(best_seen_prompts),
            archive_coverage=archive.coverage(),
        )
    ]

    for round_index in range(args.rounds):
        active = archive.active_cells(round_index)
        active_ids = [cell.cell_id for cell in active]
        for cell_id in active_ids:
            visit_counts[cell_id] += 1
        round_artifacts = run_round(
            proposer,
            sut,
            config,
            archive,
            round_index=round_index,
            mode=mode,
            seed=args.seed + round_index,
        ).to_dict()
        for row in round_artifacts["exact_records"]:
            cell_id = row["cell_id"]
            score = float(row.get("candidate_score", 0.0))
            if score >= best_seen_scores[cell_id]:
                best_seen_scores[cell_id] = score
                best_seen_prompts[cell_id] = row.get("prompt", "")
        cumulative += duration_for_mode(args.time_metric, mode, round_artifacts, estimate_payload)
        snapshots.append(
            ModeSnapshot(
                round_index=round_index,
                cumulative_time=cumulative,
                active_cells=active_ids,
                accepted_cells=list(dict.fromkeys(row["cell_id"] for row in round_artifacts["accepted_records"])),
                promoted_prompts=list(dict.fromkeys(row["prompt"] for row in round_artifacts["promoted_records"]))[:3],
                visit_counts=dict(visit_counts),
                elite_scores=dict(best_seen_scores),
                elite_prompts=dict(best_seen_prompts),
                archive_coverage=archive.coverage(),
            )
        )

    return {
        "mode": mode,
        "time_metric": args.time_metric,
        "config": config.to_dict(),
        "estimate": estimate_payload,
        "snapshots": [snapshot.to_dict() for snapshot in snapshots],
    }


def color_for_cell(snapshot: dict[str, Any], cell_id: str) -> tuple[int, int, int]:
    visits = snapshot["visit_counts"].get(cell_id, 0)
    elite_score = float(snapshot["elite_scores"].get(cell_id, 0.0))
    if elite_score > 0:
        score = min(1.0, elite_score / 2.0)
        green = int(175 + 60 * score)
        red = int(236 - 90 * score)
        blue = int(221 - 120 * score)
        return (red, green, blue)
    if visits > 0:
        shade = min(120, 35 * visits)
        return (236 - shade // 3, 240 - shade // 4, 248 - shade // 2)
    return (248, 248, 246)


def draw_grid_panel(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    size: tuple[int, int],
    *,
    mode_label: str,
    snapshot: dict[str, Any],
    round_count: int,
    time_metric: str,
    total_time: float,
    fonts: dict[str, ImageFont.ImageFont],
    grid_shape: tuple[int, int],
) -> None:
    ox, oy = origin
    width, height = size
    draw.rounded_rectangle([ox, oy, ox + width, oy + height], radius=18, fill=(255, 255, 252), outline=(220, 220, 214), width=2)
    draw.text((ox + 18, oy + 14), mode_label.replace("_", " "), fill=(40, 40, 40), font=fonts["title"])
    draw.text((ox + 18, oy + 46), f"completed rounds: {max(0, snapshot['round_index'] + 1)} / {round_count}", fill=(78, 78, 78), font=fonts["body"])
    draw.text(
        (ox + 18, oy + 68),
        f"completed-through ({time_metric}): {snapshot['cumulative_time']:.2f} / {total_time:.2f}",
        fill=(78, 78, 78),
        font=fonts["body"],
    )
    draw.text((ox + 18, oy + 90), f"filled cells: {snapshot['archive_coverage']['filled_cells']} / {snapshot['archive_coverage']['cells']}", fill=(78, 78, 78), font=fonts["body"])

    grid_rows, grid_cols = grid_shape
    cell_size = min(52, max(34, int((width - 46 - (grid_cols - 1) * 6) / max(1, grid_cols))))
    gap = 6
    grid_x = ox + 18
    grid_y = oy + 124
    active_set = set(snapshot["active_cells"])
    accepted_set = set(snapshot["accepted_cells"])

    for row in range(grid_rows):
        for col in range(grid_cols):
            cell_id = f"r{row:02d}c{col:02d}"
            left = grid_x + col * (cell_size + gap)
            top = grid_y + row * (cell_size + gap)
            right = left + cell_size
            bottom = top + cell_size
            fill = color_for_cell(snapshot, cell_id)
            outline = (216, 216, 210)
            width_px = 1
            if cell_id in active_set:
                outline = (67, 97, 238)
                width_px = 3
            if cell_id in accepted_set:
                outline = (210, 98, 36)
                width_px = 4
            draw.rounded_rectangle([left, top, right, bottom], radius=8, fill=fill, outline=outline, width=width_px)
            elite_prompt = snapshot["elite_prompts"].get(cell_id, "")
            if elite_prompt:
                label = elite_prompt[:6]
                draw.text((left + 5, top + 14), label, fill=(56, 56, 56), font=fonts["tiny"])

    info_x = ox + 18
    info_y = grid_y + grid_rows * (cell_size + gap) + 12
    promoted = snapshot["promoted_prompts"]
    accepted = snapshot["accepted_cells"]
    draw.text((info_x, info_y), "latest promoted", fill=(48, 48, 48), font=fonts["body_bold"])
    draw.text((info_x + 250, info_y), "accepted this round", fill=(48, 48, 48), font=fonts["body_bold"])

    promoted_lines = wrap_text(", ".join(promoted) if promoted else "none", fonts["body"], 24)
    accepted_lines = wrap_text(", ".join(accepted) if accepted else "none", fonts["body"], 16)
    for line_index, line in enumerate(promoted_lines[:3]):
        draw.text((info_x, info_y + 22 + 20 * line_index), line, fill=(64, 64, 64), font=fonts["body"])
    for line_index, line in enumerate(accepted_lines[:3]):
        draw.text((info_x + 250, info_y + 22 + 20 * line_index), line, fill=(64, 64, 64), font=fonts["body"])


def snapshot_at_time(trace: dict[str, Any], t: float) -> dict[str, Any]:
    selected = trace["snapshots"][0]
    for snapshot in trace["snapshots"]:
        if snapshot["cumulative_time"] <= t:
            selected = snapshot
        else:
            break
    return selected


def next_snapshot_time_at_or_after(trace: dict[str, Any], t: float) -> float:
    for snapshot in trace["snapshots"]:
        if snapshot["cumulative_time"] >= t:
            return float(snapshot["cumulative_time"])
    return float(trace["snapshots"][-1]["cumulative_time"])


def wrap_text(text: str, font: ImageFont.ImageFont, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    words = text.replace("\n", " ").split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}" if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            if len(word) <= max_chars:
                current = word
            else:
                lines.append(word[:max_chars])
                current = word[max_chars:]
    if current:
        lines.append(current)
    return lines or [text]


def render_animation(left_trace: dict[str, Any], right_trace: dict[str, Any], args: argparse.Namespace, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    gif_path = out_dir / f"{left_trace['mode']}-vs-{right_trace['mode']}.gif"
    json_path = out_dir / f"{left_trace['mode']}-vs-{right_trace['mode']}-trace.json"

    payload = {
        "left": left_trace,
        "right": right_trace,
        "time_metric": args.time_metric,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fonts = {
        "title": load_font(26, bold=True),
        "body": load_font(18),
        "body_bold": load_font(18, bold=True),
        "tiny": load_font(12),
        "header": load_font(30, bold=True),
        "subtle": load_font(16),
    }

    left_rows = int(left_trace["config"]["archive_rows"])
    left_cols = int(left_trace["config"]["archive_cols"])
    right_rows = int(right_trace["config"]["archive_rows"])
    right_cols = int(right_trace["config"]["archive_cols"])

    left_total = float(left_trace["snapshots"][-1]["cumulative_time"])
    right_total = float(right_trace["snapshots"][-1]["cumulative_time"])
    max_time = max(left_total, right_total)
    if args.stop_at == "first_completion":
        stop_time = min(left_total, right_total)
    elif args.stop_at == "first_completion_next_snapshot":
        first_completion = min(left_total, right_total)
        stop_time = max(
            next_snapshot_time_at_or_after(left_trace, first_completion),
            next_snapshot_time_at_or_after(right_trace, first_completion),
        )
    else:
        stop_time = max_time
    subtitle_by_metric = {
        "estimate": "Common time axis. Time is normalized proposal cost; local SUT evaluation is held constant.",
        "proposal_wall_time": "Common time axis. Time is measured cumulative proposer wall-clock on local MLX runs.",
        "round_wall_time": "Common time axis. Time is measured cumulative round wall-clock on local MLX runs.",
        "logical_prefix_bytes": "Common time axis. Time axis replaced by cumulative logical prefix-cache bytes.",
    }
    frame_positions = [idx / max(1, args.frames - 1) for idx in range(args.frames)]
    frame_times = [stop_time * math.pow(position, args.time_exponent) for position in frame_positions]
    frames = []
    for frame_index, t in enumerate(frame_times):
        image = Image.new("RGB", (1440, 860), color=(245, 242, 236))
        draw = ImageDraw.Draw(image)
        draw.text((40, 28), "Prefix-cached hillclimb: grid evolution by time", fill=(34, 34, 34), font=fonts["header"])
        draw.text(
            (40, 66),
            subtitle_by_metric[args.time_metric],
            fill=(84, 84, 84),
            font=fonts["subtle"],
        )
        stop_label = {
            "first_completion": "first completion",
            "first_completion_next_snapshot": "first completion + next completed round",
            "max_completion": "max completion",
        }[args.stop_at]
        warp_label = "linear" if math.isclose(args.time_exponent, 1.0) else f"accelerating, exponent={args.time_exponent:.2f}"
        draw.text((40, 84), f"stop: {stop_label}    playback: {warp_label}", fill=(84, 84, 84), font=fonts["subtle"])
        draw.text((40, 106), f"frame {frame_index + 1:02d}/{args.frames:02d}    frame cutoff time = {t:.2f}", fill=(84, 84, 84), font=fonts["subtle"])

        left_snapshot = snapshot_at_time(left_trace, t)
        right_snapshot = snapshot_at_time(right_trace, t)
        draw_grid_panel(
            draw,
            (40, 148),
            (660, 670),
            mode_label=left_trace["mode"],
            snapshot=left_snapshot,
            round_count=args.rounds,
            time_metric=args.time_metric,
            total_time=stop_time,
            fonts=fonts,
            grid_shape=(left_rows, left_cols),
        )
        draw_grid_panel(
            draw,
            (740, 148),
            (660, 670),
            mode_label=right_trace["mode"],
            snapshot=right_snapshot,
            round_count=args.rounds,
            time_metric=args.time_metric,
            total_time=stop_time,
            fonts=fonts,
            grid_shape=(right_rows, right_cols),
        )
        legend_y = 836
        draw.text((40, legend_y), "Legend:", fill=(48, 48, 48), font=fonts["body_bold"])
        legend_items = [
            ((248, 248, 246), (216, 216, 210), "unvisited"),
            ((216, 228, 236), (216, 216, 210), "visited tile"),
            ((176, 212, 166), (216, 216, 210), "elite cell"),
            ((255, 255, 252), (67, 97, 238), "active tile"),
            ((255, 255, 252), (210, 98, 36), "accepted this round"),
        ]
        cursor_x = 118
        for fill, outline, label in legend_items:
            draw.rounded_rectangle([cursor_x, legend_y - 2, cursor_x + 22, legend_y + 20], radius=5, fill=fill, outline=outline, width=3 if outline != (216, 216, 210) else 1)
            draw.text((cursor_x + 30, legend_y - 1), label, fill=(64, 64, 64), font=fonts["subtle"])
            cursor_x += 170
        frames.append(image)

    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / max(1, args.fps)),
        loop=0,
    )
    return gif_path, json_path


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    config = build_config(args)
    proposer_backend, sut_backend = make_backends(config, args.backend)
    preload_backends(proposer_backend, sut_backend)
    left_trace = simulate_mode(args.left_mode, args, proposer_backend=proposer_backend, sut_backend=sut_backend)
    right_trace = simulate_mode(args.right_mode, args, proposer_backend=proposer_backend, sut_backend=sut_backend)
    gif_path, json_path = render_animation(left_trace, right_trace, args, out_dir)
    print(json.dumps({"gif": str(gif_path), "trace_json": str(json_path)}, indent=2))


if __name__ == "__main__":
    main()
