"""Sweep identity and atomic checkpoint persistence."""

import hashlib
import os
from pathlib import Path

import torch

from binaria._selection_jobs import _FitJob


def _data_digest(data: torch.Tensor) -> str:
    values = data.detach().to(device="cpu").contiguous().numpy()
    return hashlib.sha256(values.tobytes()).hexdigest()


def _job_key(job: _FitJob) -> tuple[int, float, int]:
    """Identity of a fit: which cell, which repeat. Nothing else varies."""
    return (job.n_components, job.alpha, job.repeat)


def _write_checkpoint(
    path: Path,
    fingerprint: dict[str, object],
    completed: dict[tuple[int, float, int], dict[str, object]],
    seeds: dict[str, object],
) -> None:
    """
    Persist finished fits so an interrupted sweep can be resumed.

    Written through a temporary file and then ``os.replace``, for the same
    reason ``io.save`` does: a process killed mid-write must not leave a
    corrupt checkpoint where a good one used to be. That failure would be
    especially cruel here, since the whole point is surviving being killed.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / (path.name + ".tmp")
    torch.save(
        {"fingerprint": fingerprint, "rows": list(completed.items()), "seeds": seeds},
        tmp_path,
    )
    os.replace(tmp_path, path)


def _load_checkpoint(
    path: Path, fingerprint: dict[str, object]
) -> tuple[dict[tuple[int, float, int], dict[str, object]], dict[str, object] | None]:
    """
    Read a checkpoint, refusing it if the sweep it belongs to has changed.

    The fingerprint check is the load-bearing part. Resuming is only sound
    because a fit is a pure function of its inputs, so *every* input that
    could change a result has to match: the grid, the criterion, the
    seeding, the optimizer settings, and the data's shape and dtype.
    Silently resuming across a changed setting would splice two different
    experiments together and produce a ``cv_results_`` that never existed.

    Refusing loudly is the right failure. The alternative -- ignoring a
    stale checkpoint and refitting -- discards hours of compute just as
    silently.
    """
    # weights_only=False: this reads a file this package wrote itself.
    state = torch.load(path, weights_only=False)
    stored = state["fingerprint"]
    if stored != fingerprint:
        differing = sorted(
            key for key in set(stored) | set(fingerprint) if stored.get(key) != fingerprint.get(key)
        )
        raise ValueError(
            f"Checkpoint at {path} was written for a different sweep; "
            f"these settings differ: {differing}. Resuming would splice two "
            f"experiments together. Delete the checkpoint to start over, or "
            f"restore the original settings to continue."
        )
    seeds = state.get("seeds")
    if seeds is None and fingerprint["random_state"] is None:
        raise ValueError(
            "This unseeded checkpoint has no saved seed schedule and cannot be resumed "
            "reproducibly. Use a new checkpoint to start another sweep."
        )
    return dict(state["rows"]), seeds
