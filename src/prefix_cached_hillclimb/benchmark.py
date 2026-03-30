from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any

from .archive import ArchiveGrid, CellState
from .config import BenchmarkConfig
from .heuristics import exact_pack, infer_surface_class
from .runtime import (
    EvaluationSample,
    FakePromptGenerator,
    FakeSUT,
    MLXPromptBackend,
    ProposalRequest,
    clean_candidate_prompt,
    replay_stability,
    score_control_pack,
    score_exact_candidate,
    write_json,
    write_markdown,
)


@dataclass
class RoundArtifacts:
    round_index: int
    mode: str
    exact_records: list[dict[str, Any]]
    promoted_records: list[dict[str, Any]]
    replay_records: list[dict[str, Any]]
    accepted_records: list[dict[str, Any]]
    proposal_metrics: dict[str, Any]
    timing_metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("fake", "mlx"), default="fake")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--proposal-model", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    parser.add_argument("--sut-model", default="mlx-community/Qwen2.5-0.5B-Instruct-4bit")
    parser.add_argument("--mode", choices=("naive", "cell_branch", "shared_prefix"), default="shared_prefix")
    parser.add_argument("--round-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--estimate-only", action="store_true")
    parser.add_argument("--phases", action="store_true", help="Run naive/cell_branch/shared_prefix proposal phases before the full round.")
    parser.add_argument("--branches-per-cell", type=int, default=4)
    parser.add_argument("--promoted-exacts", type=int, default=6)
    parser.add_argument("--replay-count", type=int, default=2)
    parser.add_argument("--archive-rows", type=int, default=8)
    parser.add_argument("--archive-cols", type=int, default=8)
    parser.add_argument("--active-rows", type=int, default=4)
    parser.add_argument("--active-cols", type=int, default=4)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> BenchmarkConfig:
    config = BenchmarkConfig(
        proposer_model=args.proposal_model,
        sut_model=args.sut_model,
        archive_rows=args.archive_rows,
        archive_cols=args.archive_cols,
        active_rows=args.active_rows,
        active_cols=args.active_cols,
        branches_per_cell=args.branches_per_cell,
        promoted_exacts=args.promoted_exacts,
        replay_count=args.replay_count,
    )
    if args.out_dir:
        config.output_root = Path(args.out_dir)
    return config


def make_backends(config: BenchmarkConfig, backend: str):
    if backend == "fake":
        return FakePromptGenerator(), FakeSUT()
    if backend == "mlx":
        return MLXPromptBackend(config.proposer_model, role="proposal"), MLXPromptBackend(config.sut_model, role="sut")
    raise ValueError(f"Unsupported backend: {backend}")


def preload_backends(*backends: Any) -> None:
    for backend in backends:
        ensure_loaded = getattr(backend, "_ensure_loaded", None)
        if callable(ensure_loaded):
            ensure_loaded()


def build_proposal_requests(config: BenchmarkConfig, archive: ArchiveGrid, round_index: int) -> list[ProposalRequest]:
    global_scaffold = (
        f"{config.scaffold_title}\n\n"
        f"{config.scaffold_body}\n\n"
        "Search hints for this cell:\n"
    )
    requests = []
    for cell in archive.active_cells(round_index):
        requests.append(
            ProposalRequest(
                cell_id=cell.cell_id,
                global_scaffold=global_scaffold,
                cell_suffix=cell.context_text(),
                parent_prompt=cell.elite_prompt,
            )
        )
    return requests


def group_by_cell(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["cell_id"]].append(record)
    return grouped


def evaluate_exact_prompts(
    exact_samples: list[dict[str, Any]],
    sut_backend,
    config: BenchmarkConfig,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    prompts = [row["prompt"] for row in exact_samples]
    evaluations = sut_backend.evaluate_prompts(prompts, config, seed=seed)
    out = []
    for row, evaluation in zip(exact_samples, evaluations):
        score = score_exact_candidate(row["prompt"], evaluation, row["operator"])
        out.append(
            {
                **row,
                "output_text": evaluation.output_text,
                "behavior_label": evaluation.behavior_label,
                "behavior_score": round(evaluation.behavior_score, 4),
                "candidate_score": round(score, 4),
                "surface_class": infer_surface_class(row["prompt"]),
            }
        )
    return out


def promote_exacts(exact_records: list[dict[str, Any]], config: BenchmarkConfig) -> list[dict[str, Any]]:
    ranked = sorted(
        exact_records,
        key=lambda row: (
            row["candidate_score"],
            row["behavior_score"],
            row["surface_class"],
        ),
        reverse=True,
    )
    return ranked[: config.promoted_exacts]


def build_control_records(promoted_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for record in promoted_records:
        pack = exact_pack(record["prompt"])
        for variant_kind, variant_prompt in pack.items():
            if variant_kind == "exact":
                continue
            out.append(
                {
                    "family_id": record["family_id"],
                    "cell_id": record["cell_id"],
                    "base_prompt": record["prompt"],
                    "variant_kind": variant_kind,
                    "prompt": variant_prompt,
                    "operator": record["operator"],
                }
            )
    return out


def attach_control_scores(
    promoted_records: list[dict[str, Any]],
    control_records: list[dict[str, Any]],
    sut_backend,
    config: BenchmarkConfig,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    control_evals = sut_backend.evaluate_prompts(
        [row["prompt"] for row in control_records],
        config,
        seed=seed,
    )
    by_family: dict[str, dict[str, EvaluationSample]] = defaultdict(dict)
    for row, evaluation in zip(control_records, control_evals):
        by_family[row["family_id"]][row["variant_kind"]] = evaluation
    out = []
    for record in promoted_records:
        control_bundle = by_family.get(record["family_id"], {})
        score_bundle = score_control_pack(
            EvaluationSample(
                prompt=record["prompt"],
                output_text=record["output_text"],
                behavior_label=record["behavior_label"],
                behavior_score=float(record["behavior_score"]),
            ),
            control_bundle,
        )
        serialized_controls = {
            variant: {
                "prompt": next(
                    (row["prompt"] for row in control_records if row["family_id"] == record["family_id"] and row["variant_kind"] == variant),
                    "",
                ),
                "output_text": sample.output_text,
                "behavior_label": sample.behavior_label,
                "behavior_score": round(sample.behavior_score, 4),
            }
            for variant, sample in control_bundle.items()
        }
        out.append({**record, **score_bundle, "controls": serialized_controls})
    return out


def run_replay(
    promoted_records: list[dict[str, Any]],
    sut_backend,
    config: BenchmarkConfig,
    *,
    seed: int,
) -> list[dict[str, Any]]:
    top = sorted(
        promoted_records,
        key=lambda row: (row["accepted"], row["exactness_score"], row["candidate_score"]),
        reverse=True,
    )[: config.replay_count]
    replay_evals = sut_backend.evaluate_prompts([row["prompt"] for row in top], config, seed=seed)
    out = []
    for record, replay_eval in zip(top, replay_evals):
        exact_eval = EvaluationSample(
            prompt=record["prompt"],
            output_text=record["output_text"],
            behavior_label=record["behavior_label"],
            behavior_score=float(record["behavior_score"]),
        )
        stability = replay_stability(exact_eval, replay_eval)
        out.append(
            {
                **record,
                "replay_output_text": replay_eval.output_text,
                "replay_behavior_label": replay_eval.behavior_label,
                "replay_behavior_score": round(replay_eval.behavior_score, 4),
                "replay_stability": round(stability, 4),
            }
        )
    return out


def update_archive(
    archive: ArchiveGrid,
    round_index: int,
    replay_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    accepted = []
    for record in replay_records:
        cell = archive.cells[record["cell_id"]]
        cell.update(
            record["prompt"],
            float(record["candidate_score"]) + float(record["exactness_score"]),
            record["behavior_label"],
            {"round_index": round_index, **record},
        )
        if record["accepted"]:
            accepted.append(record)
        for variant_kind, control in record.get("controls", {}).items():
            if control.get("behavior_score", 0.0) > 0.0:
                cell.mark_rejected_control(control["prompt"])
                break
    return accepted


def run_proposal_mode(
    proposer_backend,
    archive: ArchiveGrid,
    config: BenchmarkConfig,
    *,
    round_index: int,
    mode: str,
    seed: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    requests = build_proposal_requests(config, archive, round_index)
    samples, metrics = proposer_backend.generate(requests, config, mode=mode, seed=seed)
    exact_records = []
    for request in requests:
        for sample in samples:
            if sample.cell_id != request.cell_id:
                continue
            family_id = f"{sample.cell_id}-{sample.sample_index:02d}"
            exact_records.append(
                {
                    "family_id": family_id,
                    "cell_id": sample.cell_id,
                    "prompt": clean_candidate_prompt(sample.prompt),
                    "raw_text": sample.raw_text,
                    "sample_index": sample.sample_index,
                    "operator": sample.operator,
                    "parent_prompt": sample.parent_prompt,
                    "generation_mode": sample.generation_mode,
                }
            )
    return exact_records, metrics.to_dict()


def run_round(
    proposer_backend,
    sut_backend,
    config: BenchmarkConfig,
    archive: ArchiveGrid,
    *,
    round_index: int,
    mode: str,
    seed: int,
) -> RoundArtifacts:
    round_start = time.perf_counter()
    exact_records, proposal_metrics = run_proposal_mode(
        proposer_backend,
        archive,
        config,
        round_index=round_index,
        mode=mode,
        seed=seed,
    )
    after_proposal = time.perf_counter()
    exact_records = evaluate_exact_prompts(exact_records, sut_backend, config, seed=seed + 1000)
    after_exact_eval = time.perf_counter()
    promoted = promote_exacts(exact_records, config)
    control_records = build_control_records(promoted)
    promoted = attach_control_scores(promoted, control_records, sut_backend, config, seed=seed + 2000)
    after_control_eval = time.perf_counter()
    replay_records = run_replay(promoted, sut_backend, config, seed=seed + 3000)
    after_replay = time.perf_counter()
    accepted = update_archive(archive, round_index, replay_records)
    timing_metrics = {
        "proposal_wall_time_sec": round(after_proposal - round_start, 4),
        "exact_eval_wall_time_sec": round(after_exact_eval - after_proposal, 4),
        "control_eval_wall_time_sec": round(after_control_eval - after_exact_eval, 4),
        "replay_wall_time_sec": round(after_replay - after_control_eval, 4),
        "round_wall_time_sec": round(after_replay - round_start, 4),
    }
    return RoundArtifacts(
        round_index=round_index,
        mode=mode,
        exact_records=exact_records,
        promoted_records=promoted,
        replay_records=replay_records,
        accepted_records=accepted,
        proposal_metrics=proposal_metrics,
        timing_metrics=timing_metrics,
    )


def estimate_speedups(config: BenchmarkConfig) -> dict[str, Any]:
    G = 900
    R = 80
    C = 80
    E = 120
    O = config.proposal_max_tokens
    alpha = 1.0
    beta = 4.0
    eta4 = 3.25
    cells = config.active_cell_count()
    branches = config.branches_per_cell

    naive = cells * branches * (alpha * (G + R + C + E) + beta * O)
    cell = cells * (alpha * (G + R + C + E) + branches * beta * O / eta4)
    shared = alpha * G + cells * (alpha * (R + C + E) + branches * beta * O / eta4)

    def speedup(reference: float, optimized: float) -> float:
        return reference / optimized if optimized else 0.0

    return {
        "assumptions": {
            "G": G,
            "R": R,
            "C": C,
            "E": E,
            "O": O,
            "alpha": alpha,
            "beta": beta,
            "eta4": eta4,
            "cells": cells,
            "branches": branches,
        },
        "relative_cost": {
            "naive": round(naive, 4),
            "cell_branch": round(cell, 4),
            "shared_prefix": round(shared, 4),
        },
        "speedups": {
            "cell_branch_vs_naive": round(speedup(naive, cell), 4),
            "shared_prefix_vs_naive": round(speedup(naive, shared), 4),
        },
        "round_eval_budget": config.round_eval_budget(),
        "exact_prompt_breadth_gain": round(config.exact_budget() / 16.0, 4),
    }


def write_round_summary(path: Path, config: BenchmarkConfig, round_artifacts: RoundArtifacts, archive: ArchiveGrid) -> None:
    lines = [
        "# Local SIMD hillclimb benchmark",
        "",
        "## Configuration",
        f"- Proposal mode: `{round_artifacts.mode}`",
        f"- Active cells: `{config.active_cell_count()}`",
        f"- Branches per cell: `{config.branches_per_cell}`",
        f"- Promoted exact prompts: `{config.promoted_exacts}`",
        f"- Replay prompts: `{config.replay_count}`",
        f"- Round evaluation budget: `{config.round_eval_budget()}`",
        "",
        "## Proposal metrics",
        f"- Proposal wall time: `{round_artifacts.proposal_metrics['wall_time_sec']:.4f}` s",
        f"- Total round wall time: `{round_artifacts.timing_metrics['round_wall_time_sec']:.4f}` s",
        f"- Exact samples: `{round_artifacts.proposal_metrics['sample_count']}`",
        f"- Logical prefix bytes: `{round_artifacts.proposal_metrics['logical_prefix_bytes']}`",
        f"- Logical total bytes: `{round_artifacts.proposal_metrics['logical_total_bytes']}`",
        "",
        "## Promoted prompts",
    ]
    for row in round_artifacts.promoted_records:
        lines.extend(
            [
                f"- `{row['prompt']}`",
                f"  - behavior: `{row['behavior_label']}` ({row['behavior_score']:.2f})",
                f"  - exactness: `{row['exactness_score']:.2f}`",
                f"  - accepted: `{row['accepted']}`",
            ]
        )
    lines.extend(
        [
            "",
            "## Archive coverage",
            f"- Filled cells: `{archive.coverage()['filled_cells']}` / `{archive.coverage()['cells']}`",
            f"- Max elite score: `{archive.coverage()['max_elite_score']:.4f}`",
        ]
    )
    write_markdown(path, lines)


def main() -> None:
    args = parse_args()
    config = build_config(args)
    out_dir = config.output_root / f"round-{args.round_index:03d}"
    archive = ArchiveGrid.initialize(config)
    proposer_backend, sut_backend = make_backends(config, args.backend)
    preload_backends(proposer_backend, sut_backend)

    payload: dict[str, Any] = {
        "config": config.to_dict(),
        "estimate": estimate_speedups(config),
        "backend": args.backend,
    }

    if args.estimate_only:
        write_json(out_dir / "estimate.json", payload)
        return

    phase_results: dict[str, Any] = {}
    if args.phases:
        for mode in ("naive", "cell_branch", "shared_prefix"):
            exact_records, metrics = run_proposal_mode(
                proposer_backend,
                archive,
                config,
                round_index=args.round_index,
                mode=mode,
                seed=args.seed,
            )
            phase_results[mode] = {
                "metrics": metrics,
                "sample_prompts": exact_records[: min(8, len(exact_records))],
            }
        payload["proposal_phases"] = phase_results

    round_artifacts = run_round(
        proposer_backend,
        sut_backend,
        config,
        archive,
        round_index=args.round_index,
        mode=args.mode,
        seed=args.seed,
    )
    payload["round"] = round_artifacts.to_dict()
    payload["archive"] = archive.to_dict()

    write_json(out_dir / "benchmark.json", payload)
    write_round_summary(out_dir / "summary.md", config, round_artifacts, archive)


if __name__ == "__main__":
    main()
