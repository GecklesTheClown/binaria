"""Reproducible local microbenchmarks; timings are hardware-specific.

Run with ``uv run python benchmarks/performance.py --cuda`` on a CUDA host.
The canonical baseline forms and decomposes the dense product; the compact
measurement includes sign fixing and diagnostics. Fit measurements compare
an unobserved unregularized sweep with one consuming per-iteration history.
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from functools import partial

import numpy as np
import torch

from binaria import History, canonicalize
from binaria._core import Core
from binaria._optim import fit
from binaria.validation import validate_binary_matrix


def milliseconds(fn: Callable[[], object], *, device: str, repeats: int = 5) -> float:
    """Measure the median runtime of a callable in milliseconds."""

    def sync() -> None:
        if device.startswith("cuda"):
            torch.cuda.synchronize(device)

    fn()
    sync()
    timings = []
    for _ in range(repeats):
        sync()
        started = time.perf_counter()
        fn()
        sync()
        timings.append((time.perf_counter() - started) * 1000)
    return statistics.median(timings)


def fit_once(data: torch.Tensor, *, observed: bool) -> object:
    """Fit one model with or without an observation mask."""
    core = Core(
        data.shape[0],
        data.shape[1],
        8,
        dtype=data.dtype,
        device=data.device,
        generator=torch.Generator(device=data.device).manual_seed(3),
    )
    return fit(
        core,
        data,
        optimizer="adam",
        alpha=0.0,
        max_iter=100,
        callbacks=[History(every=1000)] if observed else [],
    )


def main() -> None:
    """Run the performance benchmarks from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    if args.cuda and not torch.cuda.is_available():
        parser.error("--cuda requires an accessible CUDA device")
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(5)
    beta = rng.normal(size=(800, 8))
    energy = rng.normal(size=(8, 500))
    canonical = canonicalize(beta, energy)
    report: dict[str, object] = {
        "torch": torch.__version__,
        "numpy": np.__version__,
        "threads": args.threads,
        "canonicalization": {
            "shape": [800, 500, 8],
            "dense_svd_ms": milliseconds(
                lambda: np.linalg.svd(beta @ energy, full_matrices=False), device="cpu"
            ),
            "compact_canonicalize_ms": milliseconds(
                lambda: canonicalize(beta, energy), device="cpu"
            ),
            "max_product_error": float(
                np.max(np.abs(canonical.beta @ canonical.energy - beta @ energy))
            ),
        },
    }
    devices = ["cpu", "cuda:0"] if args.cuda else ["cpu"]
    for device in devices:
        device_results = {}
        for dtype in (torch.float32, torch.float64):
            data = torch.as_tensor(rng.integers(0, 2, (1000, 1000)), dtype=dtype, device=device)
            small = data[:256, :128].contiguous()

            device_results[str(dtype)] = {
                "validation_shape": [1000, 1000],
                "unique_ms": milliseconds(partial(torch.unique, data), device=device),
                "validate_ms": milliseconds(
                    partial(validate_binary_matrix, data, dtype=dtype), device=device
                ),
                "fit_shape": [256, 128, 8],
                "fit_iterations": 100,
                "fit_with_measurements_ms": milliseconds(
                    partial(fit_once, small, observed=True), device=device
                ),
                "fit_without_measurements_ms": milliseconds(
                    partial(fit_once, small, observed=False), device=device
                ),
            }
        report[device] = device_results
    if args.cuda:
        report["gpu"] = torch.cuda.get_device_name(0)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
