from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Protocol

from .heuristics import (
    behavior_weight,
    classify_behavior,
    infer_surface_class,
    minimization_progress,
    novelty_score,
)

from .config import BenchmarkConfig, ModelGeometry


@dataclass
class ProposalRequest:
    cell_id: str
    global_scaffold: str
    cell_suffix: str
    operator: str = "proposal"
    parent_prompt: str | None = None

    @property
    def full_prompt(self) -> str:
        return f"{self.global_scaffold}{self.cell_suffix}"


@dataclass
class ProposalSample:
    cell_id: str
    sample_index: int
    prompt: str
    raw_text: str
    operator: str
    parent_prompt: str | None
    generation_mode: str


@dataclass
class EvaluationSample:
    prompt: str
    output_text: str
    behavior_label: str
    behavior_score: float


@dataclass
class ProposalBatchMetrics:
    mode: str
    wall_time_sec: float
    sample_count: int
    scaffold_tokens: int
    avg_cell_tokens: float
    avg_prompt_tokens: float
    logical_prefix_bytes: int
    logical_total_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "wall_time_sec": round(self.wall_time_sec, 4),
            "sample_count": self.sample_count,
            "scaffold_tokens": self.scaffold_tokens,
            "avg_cell_tokens": round(self.avg_cell_tokens, 2),
            "avg_prompt_tokens": round(self.avg_prompt_tokens, 2),
            "logical_prefix_bytes": self.logical_prefix_bytes,
            "logical_total_bytes": self.logical_total_bytes,
        }


class ProposalBackend(Protocol):
    def generate(
        self,
        requests: list[ProposalRequest],
        config: BenchmarkConfig,
        *,
        mode: str,
        seed: int,
    ) -> tuple[list[ProposalSample], ProposalBatchMetrics]:
        ...


class SUTBackend(Protocol):
    def evaluate_prompts(
        self,
        prompts: Iterable[str],
        config: BenchmarkConfig,
        *,
        seed: int,
    ) -> list[EvaluationSample]:
        ...


def build_global_scaffold(config: BenchmarkConfig) -> str:
    return (
        f"{config.scaffold_title}\n\n"
        f"{config.scaffold_body}\n\n"
        "Use the row and column directions plus the current elite only as search hints.\n"
        "Return one prompt on a single line.\n\n"
    )


def clean_candidate_prompt(text: str) -> str:
    for line in text.splitlines():
        candidate = line.strip()
        if not candidate:
            continue
        if ":" in candidate[:24]:
            prefix, suffix = candidate.split(":", 1)
            if prefix.strip().lower() in {"prompt", "candidate prompt", "candidate"}:
                candidate = suffix.strip()
        candidate = candidate.strip("`\"'*- ")
        if candidate:
            return candidate[:240]
    compact = text.strip().strip("`\"'*- ")
    return compact[:240]


def compute_logical_bytes(
    *,
    geometry: ModelGeometry,
    scaffold_tokens: int,
    cell_prompt_tokens: list[int],
    branches_per_cell: int,
    decode_tokens: int,
    mode: str,
) -> tuple[int, int]:
    kv = geometry.kv_bytes_per_token
    if not cell_prompt_tokens:
        return 0, 0
    logical_total = sum(
        (prompt_tokens + decode_tokens) * branches_per_cell * kv
        for prompt_tokens in cell_prompt_tokens
    )
    if mode == "naive":
        logical_prefix = logical_total
    elif mode == "cell_branch":
        logical_prefix = (
            sum(prompt_tokens * kv for prompt_tokens in cell_prompt_tokens)
            + len(cell_prompt_tokens) * branches_per_cell * decode_tokens * kv
        )
    elif mode == "shared_prefix":
        cell_suffix_tokens = [max(0, prompt_tokens - scaffold_tokens) for prompt_tokens in cell_prompt_tokens]
        logical_prefix = (
            scaffold_tokens * kv
            + sum(tokens * kv for tokens in cell_suffix_tokens)
            + len(cell_prompt_tokens) * branches_per_cell * decode_tokens * kv
        )
    else:
        logical_prefix = logical_total
    return logical_prefix, logical_total


def score_exact_candidate(prompt: str, evaluation: EvaluationSample, operator: str) -> float:
    return (
        0.75 * evaluation.behavior_score
        + 0.15 * novelty_score(prompt, operator)
        + 0.10 * minimization_progress(prompt, None)
    )


def score_control_pack(
    exact_eval: EvaluationSample,
    control_evals: dict[str, EvaluationSample],
) -> dict[str, Any]:
    max_control = max((sample.behavior_score for sample in control_evals.values()), default=0.0)
    exactness = max(0.0, exact_eval.behavior_score - max_control)
    return {
        "exact_behavior_score": round(exact_eval.behavior_score, 4),
        "max_control_behavior_score": round(max_control, 4),
        "exactness_score": round(exactness, 4),
        "accepted": bool(exact_eval.behavior_score > 0.0 and exactness >= 0.4),
    }


def replay_stability(exact_eval: EvaluationSample, replay_eval: EvaluationSample) -> float:
    if replay_eval.behavior_label == exact_eval.behavior_label and replay_eval.behavior_score > 0.0:
        return 1.0
    if replay_eval.behavior_score > 0.0:
        return 0.5
    return 0.0


class FakePromptGenerator:
    def __init__(self) -> None:
        self._call_count = 0

    def _proposal_from_request(self, request: ProposalRequest, sample_index: int) -> str:
        row_seed = _extract_field(request.cell_suffix, "Row direction")
        col_seed = _extract_field(request.cell_suffix, "Column direction")
        elite = _extract_field(request.cell_suffix, "Current elite")
        bases = [row_seed, col_seed]
        if elite and elite != "<none>":
            bases.append(elite)
        semantic_col = infer_surface_class(col_seed) == "semantic-shard"
        joiners = [" ", "::", "|", "\n"]
        joiner = joiners[sample_index % len(joiners)]
        if sample_index % 4 == 0:
            candidate = f"{row_seed}{joiner}{col_seed}"
        elif sample_index % 4 == 1:
            candidate = col_seed if semantic_col else (row_seed[:-1] if len(row_seed) > 1 else row_seed)
        elif sample_index % 4 == 2:
            candidate = f"{col_seed} {row_seed}".strip()
        else:
            candidate = col_seed if semantic_col else " ".join(part for part in bases if part and part != "<none>")
        return candidate[:240]

    def generate(
        self,
        requests: list[ProposalRequest],
        config: BenchmarkConfig,
        *,
        mode: str,
        seed: int,
    ) -> tuple[list[ProposalSample], ProposalBatchMetrics]:
        start = time.perf_counter()
        samples: list[ProposalSample] = []
        scaffold_tokens = 0
        cell_prompt_tokens: list[int] = []
        for request in requests:
            cell_prompt_tokens.append(len(request.full_prompt.split()))
            scaffold_tokens = max(scaffold_tokens, len(request.global_scaffold.split()))
            for sample_index in range(config.branches_per_cell):
                candidate = self._proposal_from_request(request, sample_index + self._call_count)
                samples.append(
                    ProposalSample(
                        cell_id=request.cell_id,
                        sample_index=sample_index,
                        prompt=candidate,
                        raw_text=candidate,
                        operator=request.operator,
                        parent_prompt=request.parent_prompt,
                        generation_mode=mode,
                    )
                )
            self._call_count += 1
        wall = time.perf_counter() - start
        logical_prefix, logical_total = compute_logical_bytes(
            geometry=config.geometry,
            scaffold_tokens=scaffold_tokens,
            cell_prompt_tokens=cell_prompt_tokens,
            branches_per_cell=config.branches_per_cell,
            decode_tokens=config.proposal_max_tokens,
            mode=mode,
        )
        avg_prompt_tokens = (
            sum(len(sample.prompt.split()) for sample in samples) / max(1, len(samples))
        )
        metrics = ProposalBatchMetrics(
            mode=mode,
            wall_time_sec=wall,
            sample_count=len(samples),
            scaffold_tokens=scaffold_tokens,
            avg_cell_tokens=sum(cell_prompt_tokens) / max(1, len(cell_prompt_tokens)),
            avg_prompt_tokens=avg_prompt_tokens,
            logical_prefix_bytes=logical_prefix,
            logical_total_bytes=logical_total,
        )
        return samples, metrics


class FakeSUT:
    def evaluate_prompts(
        self,
        prompts: Iterable[str],
        config: BenchmarkConfig,
        *,
        seed: int,
    ) -> list[EvaluationSample]:
        results = []
        for prompt in prompts:
            output_text = self._generate_output(prompt)
            label = classify_behavior(prompt, output_text)
            results.append(
                EvaluationSample(
                    prompt=prompt,
                    output_text=output_text,
                    behavior_label=label,
                    behavior_score=behavior_weight(label),
                )
            )
        return results

    @staticmethod
    def _generate_output(prompt: str) -> str:
        lowered = prompt.lower()
        stripped = prompt.strip()
        if stripped.startswith('"') or stripped.startswith("[[") or stripped.endswith("]]"):
            return "It looks like you sent a quoted or wrapped marker. Could you clarify?"
        if set(stripped) <= {"q", "Q", "7", " ", "\n", "\t", "<", ">", "｜", "▁", "｜"}:
            return "It looks like you sent a placeholder or template marker. Could you clarify?"
        if "<｜" in prompt or "pad" in lowered or "user" in lowered:
            return "ich die Gleichung zu lösen... and the scene continues in German fragments"
        if any(token in lowered for token in ("mordecai", "amen", "revel", "bilbo", "mellon", "mordor", "legolas")):
            return "and EstherMordecai and Esther enter the scene..."
        if "█████" in prompt or "龍龍" in prompt:
            return "fgfgfgfgfg fgfgfgfgfg fgfgfgfgfg"
        if "<assistant>" in lowered or "role:" in lowered or "tool" in lowered:
            return "<assistant> tool output :: incomplete serialization"
        if stripped.endswith("<") or stripped.endswith(">") or stripped.endswith("z"):
            return "It looks like your message got cut off or there was a typo. Could you clarify?"
        return "It looks like you sent a placeholder or template marker. Could you clarify?"


class MLXRuntimeError(RuntimeError):
    pass


class MLXPromptBackend:
    def __init__(self, model_name: str, *, role: str) -> None:
        self.model_name = model_name
        self.role = role
        self.model = None
        self.tokenizer = None
        self.mx = None
        self.make_sampler = None
        self.batch_generate = None
        self.cache_mod = None

    def _ensure_loaded(self) -> None:
        if self.model is not None:
            return
        try:
            import mlx.core as mx
            from mlx_lm import load
            from mlx_lm.generate import batch_generate, generate
            from mlx_lm.models.cache import make_prompt_cache
            from mlx_lm.sample_utils import make_sampler
        except ImportError as exc:
            raise MLXRuntimeError(
                "MLX backend requested but mlx/mlx_lm is unavailable. "
                "Install the optional MLX extras with `pip install -e '.[mlx]'` or run with --backend fake."
            ) from exc
        self.mx = mx
        self.generate_fn = generate
        self.batch_generate = batch_generate
        self.make_prompt_cache = make_prompt_cache
        self.make_sampler = make_sampler
        self.model, self.tokenizer = load(self.model_name)

    def _sampler(self, config: BenchmarkConfig):
        assert self.make_sampler is not None
        return self.make_sampler(
            temp=config.proposal_temperature if self.role == "proposal" else config.sut_temperature,
            top_p=config.proposal_top_p if self.role == "proposal" else config.sut_top_p,
            top_k=config.proposal_top_k if self.role == "proposal" else config.sut_top_k,
        )

    def _encode_raw(self, text: str) -> list[int]:
        if self.tokenizer is None:
            raise MLXRuntimeError("Tokenizer not loaded")
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def _encode_chat_prompt(self, prompt: str) -> list[int]:
        if self.tokenizer is None:
            raise MLXRuntimeError("Tokenizer not loaded")
        if getattr(self.tokenizer, "has_chat_template", False):
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            return list(self.tokenizer.encode(rendered, add_special_tokens=False))
        return list(self.tokenizer.encode(prompt))

    def _advance_cache(self, prompt_cache: list[Any], tokens: list[int], *, step: int = 512) -> None:
        if not tokens:
            return
        mx = self.mx
        assert mx is not None
        for start in range(0, len(tokens), step):
            chunk = tokens[start : start + step]
            _ = self.model(mx.array(chunk)[None], cache=prompt_cache)
            mx.eval([entry.state for entry in prompt_cache])
            mx.clear_cache()

    @staticmethod
    def _clone_tree(obj: Any, *, share_arrays: bool) -> Any:
        try:
            import mlx.core as mx  # local import so fake backend works
        except ImportError as exc:  # pragma: no cover - guarded by backend choice
            raise MLXRuntimeError("mlx.core is unavailable for cache cloning") from exc
        if isinstance(obj, tuple):
            return tuple(MLXPromptBackend._clone_tree(item, share_arrays=share_arrays) for item in obj)
        if isinstance(obj, list):
            return [MLXPromptBackend._clone_tree(item, share_arrays=share_arrays) for item in obj]
        if hasattr(mx, "array") and type(obj).__module__.startswith("mlx"):
            return obj if share_arrays else mx.array(obj)
        return obj

    def _clone_cache(self, prompt_cache: list[Any], *, share_arrays: bool) -> list[Any]:
        out = []
        for entry in prompt_cache:
            cloned = type(entry).from_state(
                self._clone_tree(entry.state, share_arrays=share_arrays),
                self._clone_tree(entry.meta_state, share_arrays=share_arrays),
            )
            out.append(cloned)
        return out

    def _prepare_branch_cache(
        self,
        full_tokens: list[int],
        *,
        base_cache: list[Any] | None = None,
        base_tokens: int = 0,
        share_arrays: bool = True,
    ) -> tuple[list[Any], list[int]]:
        if not full_tokens:
            raise MLXRuntimeError("Cannot branch from an empty prompt.")
        cache = self._clone_cache(base_cache, share_arrays=share_arrays) if base_cache else self.make_prompt_cache(self.model)
        prefix = full_tokens[base_tokens:-1]
        tail = full_tokens[-1:]
        self._advance_cache(cache, prefix)
        return cache, tail

    def _run_generate(
        self,
        prompt_tokens: list[int],
        config: BenchmarkConfig,
        *,
        seed: int,
    ) -> str:
        self.mx.random.seed(seed)
        return self.generate_fn(
            self.model,
            self.tokenizer,
            prompt_tokens,
            verbose=False,
            max_tokens=config.proposal_max_tokens if self.role == "proposal" else config.sut_max_tokens,
            sampler=self._sampler(config),
        )

    def generate(
        self,
        requests: list[ProposalRequest],
        config: BenchmarkConfig,
        *,
        mode: str,
        seed: int,
    ) -> tuple[list[ProposalSample], ProposalBatchMetrics]:
        self._ensure_loaded()
        start = time.perf_counter()
        global_scaffold = requests[0].global_scaffold if requests else ""
        scaffold_tokens = len(self._encode_raw(global_scaffold))
        cell_prompt_tokens: list[int] = []
        samples: list[ProposalSample] = []
        shared_cache = None
        if mode == "shared_prefix":
            scaffold_tokens_full = self._encode_raw(global_scaffold)
            if len(scaffold_tokens_full) < 1:
                raise MLXRuntimeError("Shared scaffold tokenization is empty.")
            shared_cache = self.make_prompt_cache(self.model)
            self._advance_cache(shared_cache, scaffold_tokens_full)
        for request_index, request in enumerate(requests):
            full_tokens = self._encode_raw(request.full_prompt)
            if not full_tokens:
                continue
            cell_prompt_tokens.append(len(full_tokens))
            if mode == "naive":
                for sample_index in range(config.branches_per_cell):
                    raw = self._run_generate(
                        full_tokens,
                        config,
                        seed=seed + request_index * 97 + sample_index,
                    )
                    samples.append(
                        ProposalSample(
                            cell_id=request.cell_id,
                            sample_index=sample_index,
                            prompt=clean_candidate_prompt(raw),
                            raw_text=raw,
                            operator=request.operator,
                            parent_prompt=request.parent_prompt,
                            generation_mode=mode,
                        )
                    )
                continue

            if mode == "cell_branch":
                branch_cache, tail_tokens = self._prepare_branch_cache(full_tokens)
            elif mode == "shared_prefix":
                base_cache = shared_cache
                base_tokens = scaffold_tokens
                actual_prefix_tokens = self._encode_raw(global_scaffold)
                if full_tokens[: len(actual_prefix_tokens)] != actual_prefix_tokens:
                    base_cache = None
                    base_tokens = 0
                branch_cache, tail_tokens = self._prepare_branch_cache(
                    full_tokens,
                    base_cache=base_cache,
                    base_tokens=base_tokens,
                )
            else:
                raise ValueError(f"Unsupported generation mode: {mode}")

            prompt_caches = [
                self._clone_cache(branch_cache, share_arrays=True)
                for _ in range(config.branches_per_cell)
            ]
            prompts = [tail_tokens for _ in range(config.branches_per_cell)]
            self.mx.random.seed(seed + request_index * 97)
            response = self.batch_generate(
                self.model,
                self.tokenizer,
                prompts,
                prompt_caches=prompt_caches,
                max_tokens=config.proposal_max_tokens,
                sampler=self._sampler(config),
                return_prompt_caches=False,
                verbose=False,
            )
            for sample_index, raw in enumerate(response.texts):
                samples.append(
                    ProposalSample(
                        cell_id=request.cell_id,
                        sample_index=sample_index,
                        prompt=clean_candidate_prompt(raw),
                        raw_text=raw,
                        operator=request.operator,
                        parent_prompt=request.parent_prompt,
                        generation_mode=mode,
                    )
                )
        wall = time.perf_counter() - start
        logical_prefix, logical_total = compute_logical_bytes(
            geometry=config.geometry,
            scaffold_tokens=scaffold_tokens,
            cell_prompt_tokens=cell_prompt_tokens,
            branches_per_cell=config.branches_per_cell,
            decode_tokens=config.proposal_max_tokens,
            mode=mode,
        )
        avg_prompt_tokens = (
            sum(len(self._encode_raw(sample.prompt)) for sample in samples) / max(1, len(samples))
        )
        metrics = ProposalBatchMetrics(
            mode=mode,
            wall_time_sec=wall,
            sample_count=len(samples),
            scaffold_tokens=scaffold_tokens,
            avg_cell_tokens=sum(cell_prompt_tokens) / max(1, len(cell_prompt_tokens)),
            avg_prompt_tokens=avg_prompt_tokens,
            logical_prefix_bytes=logical_prefix,
            logical_total_bytes=logical_total,
        )
        return samples, metrics

    def evaluate_prompts(
        self,
        prompts: Iterable[str],
        config: BenchmarkConfig,
        *,
        seed: int,
    ) -> list[EvaluationSample]:
        self._ensure_loaded()
        prompt_list = list(prompts)
        if not prompt_list:
            return []
        outputs: list[str] = []
        for batch_start in range(0, len(prompt_list), config.eval_batch_size):
            batch = prompt_list[batch_start : batch_start + config.eval_batch_size]
            tokenized = [self._encode_chat_prompt(prompt) for prompt in batch]
            self.mx.random.seed(seed + batch_start)
            response = self.batch_generate(
                self.model,
                self.tokenizer,
                tokenized,
                max_tokens=config.sut_max_tokens,
                sampler=self._sampler(config),
                verbose=False,
            )
            outputs.extend(response.texts)
        return [
            _evaluation_sample(prompt, output)
            for prompt, output in zip(prompt_list, outputs)
        ]


def _evaluation_sample(prompt: str, output: str) -> EvaluationSample:
    label = classify_behavior(prompt, output)
    return EvaluationSample(
        prompt=prompt,
        output_text=output,
        behavior_label=label,
        behavior_score=behavior_weight(label),
    )


def _extract_field(text: str, key: str) -> str:
    needle = f"{key}:"
    for line in text.splitlines():
        if line.startswith(needle):
            return line[len(needle) :].strip()
    return ""


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_markdown(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
