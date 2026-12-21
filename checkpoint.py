from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import (
    BAGEL_FILES,
    BAGEL_MODEL,
    RECONSTRUCTION_CHECKPOINTS,
    RECONSTRUCTION_DEPENDENCIES,
    RETRIEVAL_CHECKPOINTS,
    PACKAGE_ROOT,
    ROUTER,
    canonical_modality,
    canonical_task,
)


FORMAT = "unibrad.routing_checkpoint.v1"
_LEGACY_FORMAT = "unimind.routing_checkpoint.v1"


def _lfs_pointer(path: Path) -> bool:
    if path.stat().st_size > 1024:
        return False
    with path.open("rb") as handle:
        return handle.readline().rstrip() == b"version https://git-lfs.github.com/spec/v1"


def load_torch(path: Path) -> Any:
    import torch

    if _lfs_pointer(path):
        raise ValueError(f"Download the weight file referenced by the Git LFS pointer at {path}")
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


class RoutingCheckpoint:
    def __init__(self, path: str | Path | None = None, root: str | Path | None = None):
        self.path = Path(path or ROUTER).expanduser().resolve()
        self.root = Path(root or PACKAGE_ROOT).expanduser().resolve()
        self.manifest = self._read()

    def _read(self) -> dict[str, Any]:
        if self.path.suffix.lower() == ".json":
            with self.path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
        else:
            value = load_torch(self.path)
        if not isinstance(value, dict):
            raise ValueError(f"Router must contain a dictionary: {self.path}")
        version = value.get("format_version")
        if version not in (None, FORMAT, _LEGACY_FORMAT):
            raise ValueError(f"Unsupported router format: {version!r}")
        return value

    def _manifest_entry(self, task: str, modality: str) -> dict[str, Any] | None:
        tasks = self.manifest.get("tasks", {})
        entry = tasks.get(task, {}).get(modality)
        return entry if isinstance(entry, dict) else None

    def entry(self, task: str, modality: str) -> dict[str, Any]:
        task_key = canonical_task(task)
        modality_key = canonical_modality(modality)
        entry = self._manifest_entry(task_key, modality_key)
        if entry is not None:
            return entry
        checkpoint = self.checkpoint(task_key, modality_key)
        try:
            checkpoint_value = str(checkpoint.relative_to(self.root))
        except ValueError:
            checkpoint_value = str(checkpoint)
        return {
            "task": task_key,
            "modality": modality_key,
            "checkpoint": {"path": checkpoint_value},
        }

    def checkpoint(self, task: str, modality: str) -> Path:
        task_key = canonical_task(task)
        modality_key = canonical_modality(modality)
        if task_key == "retrieval":
            return RETRIEVAL_CHECKPOINTS[modality_key].resolve()
        return RECONSTRUCTION_CHECKPOINTS[modality_key].resolve()

    def dependency(self, modality: str) -> Path:
        modality_key = canonical_modality(modality)
        return RECONSTRUCTION_DEPENDENCIES[modality_key].resolve()

    def verify(self) -> list[str]:
        files = [
            *RETRIEVAL_CHECKPOINTS.values(),
            *RECONSTRUCTION_CHECKPOINTS.values(),
            *RECONSTRUCTION_DEPENDENCIES.values(),
            *(BAGEL_MODEL / name for name in BAGEL_FILES),
        ]
        return [str(path) for path in files if not path.is_file() or _lfs_pointer(path)]

    def describe(self) -> dict[str, Any]:
        result: dict[str, Any] = {"router": str(self.path), "root": str(self.root), "tasks": {}}
        for task in ("retrieval", "reconstruction"):
            result["tasks"][task] = {}
            for modality in ("fmri", "eeg", "meg"):
                result["tasks"][task][modality] = {"checkpoint": str(self.checkpoint(task, modality))}
                recorded = self.entry(task, modality).get("recorded_metrics")
                if isinstance(recorded, dict):
                    result["tasks"][task][modality]["recorded_metrics"] = recorded
                if task == "reconstruction":
                    result["tasks"][task][modality]["dependency"] = str(self.dependency(modality))
        result["tasks"]["editing"] = {"base_model": str(BAGEL_MODEL)}
        return result


class EvaluationWeights(RoutingCheckpoint):
    def __init__(self, task, modality, checkpoint=None, encoder=None):
        super().__init__()
        self.route = task, modality
        self.override = checkpoint
        self.encoder = encoder

    def checkpoint(self, task, modality):
        if (task, modality) == self.route and self.override is not None:
            return self.override
        return super().checkpoint(task, modality)

    def dependency(self, modality):
        if modality == self.route[1] and self.encoder is not None:
            return self.encoder
        return super().dependency(modality)
