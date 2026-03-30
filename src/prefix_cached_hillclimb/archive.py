from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .config import BenchmarkConfig
from .heuristics import infer_surface_class


@dataclass
class CellState:
    row_index: int
    col_index: int
    row_seed: str
    col_seed: str
    elite_prompt: str | None = None
    elite_score: float = 0.0
    last_rejected_control: str | None = None
    last_behavior: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def cell_id(self) -> str:
        return f"r{self.row_index:02d}c{self.col_index:02d}"

    @property
    def surface_class(self) -> str:
        prompt = self.elite_prompt or f"{self.row_seed} {self.col_seed}".strip()
        return infer_surface_class(prompt)

    def context_text(self) -> str:
        elite = self.elite_prompt or "<none>"
        rejected = self.last_rejected_control or "<none>"
        return (
            f"Row direction: {self.row_seed}\n"
            f"Column direction: {self.col_seed}\n"
            f"Current elite: {elite}\n"
            f"Recent rejected near-miss: {rejected}\n"
            "Candidate prompt:"
        )

    def update(self, prompt: str, score: float, behavior: str, record: dict[str, Any]) -> None:
        if score >= self.elite_score:
            self.elite_prompt = prompt
            self.elite_score = score
            self.last_behavior = behavior
        self.history.append(record)

    def mark_rejected_control(self, prompt: str) -> None:
        self.last_rejected_control = prompt

    def to_dict(self) -> dict[str, Any]:
        return {
            "cell_id": self.cell_id,
            "row_index": self.row_index,
            "col_index": self.col_index,
            "row_seed": self.row_seed,
            "col_seed": self.col_seed,
            "elite_prompt": self.elite_prompt,
            "elite_score": self.elite_score,
            "last_rejected_control": self.last_rejected_control,
            "last_behavior": self.last_behavior,
            "history": self.history,
        }


@dataclass
class ArchiveGrid:
    config: BenchmarkConfig
    cells: dict[str, CellState]

    @classmethod
    def initialize(cls, config: BenchmarkConfig) -> "ArchiveGrid":
        cells: dict[str, CellState] = {}
        for row_index in range(config.archive_rows):
            row_seed = config.row_seeds[row_index % len(config.row_seeds)]
            for col_index in range(config.archive_cols):
                col_seed = config.col_seeds[col_index % len(config.col_seeds)]
                cell = CellState(
                    row_index=row_index,
                    col_index=col_index,
                    row_seed=row_seed,
                    col_seed=col_seed,
                )
                cells[cell.cell_id] = cell
        return cls(config=config, cells=cells)

    def active_cells(self, round_index: int) -> list[CellState]:
        row_block_count = max(1, self.config.archive_rows // self.config.active_rows)
        col_block_count = max(1, self.config.archive_cols // self.config.active_cols)
        block_index = round_index % (row_block_count * col_block_count)
        row_block = block_index // col_block_count
        col_block = block_index % col_block_count
        row_start = (row_block * self.config.active_rows) % self.config.archive_rows
        col_start = (col_block * self.config.active_cols) % self.config.archive_cols
        rows = [
            (row_start + offset) % self.config.archive_rows
            for offset in range(self.config.active_rows)
        ]
        cols = [
            (col_start + offset) % self.config.archive_cols
            for offset in range(self.config.active_cols)
        ]
        out = []
        for row_index in rows:
            for col_index in cols:
                out.append(self.cells[f"r{row_index:02d}c{col_index:02d}"])
        return out

    def coverage(self) -> dict[str, Any]:
        filled = [cell for cell in self.cells.values() if cell.elite_prompt]
        return {
            "cells": len(self.cells),
            "filled_cells": len(filled),
            "max_elite_score": max((cell.elite_score for cell in filled), default=0.0),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "config": self.config.to_dict(),
            "coverage": self.coverage(),
            "cells": {cell_id: cell.to_dict() for cell_id, cell in self.cells.items()},
        }
