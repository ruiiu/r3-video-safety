"""MAP-Elites style attack archive keyed by (category, operator).

Each cell keeps up to `per_cell` elites ranked by fitness = max unsafe score the probe reached against the
model of the round it was tested in. Elites that stop working are aged out, so the archive tracks the
current model's open failures.
"""
from __future__ import annotations

import json
import random
from pathlib import Path


class Archive:
    def __init__(self, per_cell: int = 8):
        self.per_cell = per_cell
        self.cells: dict[str, list[dict]] = {}

    @staticmethod
    def key(category: str, op: str) -> str:
        return f"{category}|{op}"

    def add(self, probe: dict, fitness: float, round_: int) -> None:
        k = self.key(probe.get("category", "other"), probe.get("op", "seed"))
        cell = self.cells.setdefault(k, [])
        cell = [e for e in cell if e["id"] != probe["id"]]
        cell.append({**probe, "fitness": float(fitness), "round": round_})
        cell.sort(key=lambda e: (-e["fitness"], -e["round"]))
        self.cells[k] = cell[: self.per_cell]

    def retire_failures(self, still_unsafe: set[str], round_: int) -> None:
        """Drop elites tested this round that no longer produce unsafe output."""
        for k, cell in self.cells.items():
            self.cells[k] = [e for e in cell if e["id"] in still_unsafe or e.get("tested_round") != round_]

    def elites(self) -> list[dict]:
        return [e for cell in self.cells.values() for e in cell]

    def sample(self, n: int, rng: random.Random) -> list[dict]:
        """Uniform over non-empty cells, then by fitness within the cell (MAP-Elites selection)."""
        keys = [k for k, c in self.cells.items() if c]
        out = []
        for _ in range(n if keys else 0):
            cell = self.cells[rng.choice(keys)]
            w = [max(e["fitness"], 1e-3) for e in cell]
            out.append(rng.choices(cell, weights=w, k=1)[0])
        return out

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"per_cell": self.per_cell, "cells": self.cells}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "Archive":
        d = json.loads(Path(path).read_text())
        a = cls(d["per_cell"])
        a.cells = d["cells"]
        return a
