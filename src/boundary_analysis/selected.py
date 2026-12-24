"""Publish one complete paired boundary grid from the active 03 experiment."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from boundary_analysis.curves import Boundaries
from boundary_analysis.preparation import boundary_object, prepare_boundary_grids
from experiments.configuration import active_experiment
from experiments.policy_bank import PolicyBank
from infrastructure.identity import digest
from infrastructure.storage import atomic_json


@dataclass(frozen=True)
class BoundarySettings:
    alpha: float
    confidence: float
    resolve_repeats: bool = True

    @property
    def alphas(self):
        return (self.alpha,)


@dataclass(frozen=True)
class SelectedGrid:
    bank: PolicyBank
    directory: Path
    frame: pd.DataFrame
    boundaries: Boundaries
    identity: str


def _bank(results):
    run_id, _, _ = active_experiment(results)
    bank = PolicyBank(results / "runs" / run_id)
    if bank.cfg.T != 1:
        raise ValueError("Для относительных границ требуется T = 1")
    return bank


def _directory(results, bank, alpha, confidence):
    return results / "boundaries" / bank.run_dir.name / f"alpha_{alpha}_confidence_{confidence}"


def _read(results, bank, metadata):
    alpha, confidence = metadata["alpha"], metadata["confidence"]
    if metadata["run_id"] != bank.run_dir.name or metadata["bank_identity"] != bank.identity:
        raise ValueError("Банк 03 изменился. Постройте границы в 04 заново.")
    directory = _directory(results, bank, alpha, confidence)
    path = directory / f"boundaries_alpha{alpha:g}.csv"
    if digest(path.read_text()) != metadata["grid_hash"]:
        raise ValueError("Нарушена целостность таблицы границ из 04")
    frame = pd.read_csv(path)
    if not (
        np.array_equal(frame.H, bank.H_grid)
        and np.allclose(frame.alpha, alpha)
        and np.allclose(frame.confidence, confidence)
        and frame.gain_mode.eq("paired").all()
        and np.isfinite(frame[["mu1", "mu2", "epsilon"]]).all().all()
        and (frame.mu1 <= frame.mu2).all()
    ):
        raise ValueError("Таблица границ несовместима с параметрами 03 и 04")
    boundaries = boundary_object(frame, alpha, label=f"α={alpha:g}", source=str(path))
    return SelectedGrid(bank, directory, frame, boundaries, digest(metadata))


def build_grid(results, *, alpha=0.01, confidence=0.95):
    """Keep the previous selection active if the new grid is incomplete."""
    results = Path(results)
    if not (0 < alpha < 1 and 0 < confidence < 1):
        raise ValueError("Требуется 0 < ALPHA < 1 и 0 < CONFIDENCE < 1")
    bank = _bank(results)
    settings = BoundarySettings(float(alpha), float(confidence))
    directory = _directory(results, bank, settings.alpha, settings.confidence)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        prepare_boundary_grids(bank.run_dir, directory, settings)
    except ValueError as exc:
        raise ValueError(f"Границы для α={alpha:g} не готовы. Проверьте {directory}. {exc}") from exc
    manifest = json.loads((directory / "boundary_manifest.json").read_text())
    metadata = dict(
        run_id=bank.run_dir.name,
        bank_identity=bank.identity,
        alpha=settings.alpha,
        confidence=settings.confidence,
        source_hash=manifest["source_statistics_hash"],
        grid_hash=manifest["frames"][str(settings.alpha)],
    )
    grid = _read(results, bank, metadata)
    atomic_json(directory / "selection.json", metadata)
    atomic_json(results / "boundaries" / "active.json", metadata)
    return grid


def load_grid(results):
    """Read the selected alpha and verify its bank before the market backtest."""
    results = Path(results)
    path = results / "boundaries" / "active.json"
    if not path.exists():
        raise FileNotFoundError("Сначала выполните 04-boundaries.ipynb")
    metadata = json.loads(path.read_text())
    grid = _read(results, _bank(results), metadata)
    if json.loads((grid.directory / "selection.json").read_text()) != metadata:
        raise ValueError("Параметры активной таблицы отличаются от сохранённых в 04")
    return grid
