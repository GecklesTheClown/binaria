"""CUDA regressions; skipped on hosts without an accessible CUDA device."""

import warnings
from itertools import pairwise

import numpy as np
import pytest
import torch

from binaria import History, MultiGPUExecutor, SiGMoiD, SiGMoiDSelector, load, save
from binaria._core import Core
from binaria._optim import fit
from binaria.selection import make_block_mask

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_cuda_masked_analytic_and_autograd_fits_agree(dtype, optimizer) -> None:
    generator = torch.Generator().manual_seed(8)
    data = torch.randint(0, 2, (48, 32), dtype=dtype, generator=generator).cuda()
    beta = torch.randn(48, 4, dtype=dtype, generator=generator).cuda() * 0.01
    energy = torch.randn(4, 32, dtype=dtype, generator=generator).cuda() * 0.01
    mask, _ = make_block_mask(48, 32, seed=4, dtype=dtype, device="cuda")
    predictions = []
    for gradient in ("analytic", "autograd"):
        core = Core(48, 32, 4, beta=beta.clone(), energy=energy.clone())
        fit(
            core,
            data,
            mask=mask,
            alpha=0.1,
            gradient=gradient,
            optimizer=optimizer,
            lr=0.01 if optimizer == "adam" else 1e-4,
            max_iter=30,
            tol=0.0,
        )
        predictions.append(torch.sigmoid(core()).detach())
    tolerance = 1e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(predictions[0], predictions[1], atol=tolerance, rtol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_inference_and_diagnostic_save_round_trip(dtype, tmp_path) -> None:
    data = np.random.default_rng(4).integers(0, 2, (24, 16))
    model = SiGMoiD(
        3,
        device="cuda",
        dtype=dtype,
        alpha=0.0,
        max_iter=10,
        random_state=3,
        callbacks=[History(diagnostics=True)],
    ).fit(data)
    energy = model._core.energy.detach().clone()
    embedding = model.transform(data[:6], output="torch")
    assert embedding.device.type == "cuda"
    assert torch.isfinite(embedding).all()
    assert torch.equal(model._core.energy, energy)
    assert model.history_.factor_norm[-1] > 0
    path = tmp_path / "cuda.pt"
    save(model, path)
    restored = load(path)
    assert restored._core.beta.device.type == "cpu"
    assert restored.history_.as_dict() == model.history_.as_dict()
    assert restored.n_features_in_ == data.shape[1]
    assert np.array_equal(restored.components_, model.components_)


def _cached_datasets(_: int) -> int:
    from binaria._selection_jobs import _DATA_CACHE

    return len(_DATA_CACHE)


def test_cuda_spawned_sweep_matches_serial_and_bounds_cached_data(tmp_path) -> None:
    data = np.random.default_rng(9).integers(0, 2, (24, 16))
    settings = {
        "alpha_range": (0.0, 0.1),
        "n_repeats": 2,
        "max_iter": 10,
        "random_state": 3,
        "device": "cuda:0",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        serial = SiGMoiDSelector([2, 3], **settings).fit(data)
        with MultiGPUExecutor(devices=["cuda:0"]) as pool:
            path = tmp_path / "sweep.pt"
            parallel = SiGMoiDSelector([2, 3], executor=pool, checkpoint=path, **settings).fit(data)
            for _ in range(2):
                SiGMoiDSelector([2, 3], executor=pool, **settings).fit(1 - data)
                assert pool.map(_cached_datasets, [0]) == [1]
            resumed = SiGMoiDSelector([2, 3], executor=pool, checkpoint=path, **settings).fit(data)
    for column in serial.cv_results_:
        if column != "fit_time":
            assert np.array_equal(serial.cv_results_[column], parallel.cv_results_[column]), column
        assert np.array_equal(parallel.cv_results_[column], resumed.cv_results_[column]), column


def test_cuda_squarem_float32_converges_with_intercept() -> None:
    generator = torch.Generator().manual_seed(12)
    beta_true = torch.randn(64, 3, dtype=torch.float32, generator=generator)
    energy_true = torch.randn(3, 32, dtype=torch.float32, generator=generator)
    data = torch.bernoulli(torch.sigmoid(-(beta_true @ energy_true)), generator=generator).cuda()

    model = SiGMoiD(
        3,
        optimizer="squarem",
        fit_intercept=True,
        alpha=0.3,
        dtype=torch.float32,
        device="cuda",
        patience=10,
        max_iter=300,
        random_state=0,
        callbacks=[History(diagnostics=True)],
    ).fit(data)

    assert model.converged_ is True
    assert model._core.beta.device.type == "cuda"
    assert model._core.beta.dtype == torch.float32
    assert model._core.intercept is not None
    assert model._core.intercept.device.type == "cuda"
    assert model._core.intercept.dtype == torch.float32
    objectives = model.history_.objective
    assert all(b >= a - 1e-4 for a, b in pairwise(objectives))
    transformed = model.transform(data[:8], output="torch")
    assert transformed.device.type == "cuda"
    assert transformed.dtype == torch.float32
    assert torch.isfinite(transformed).all()


def test_cuda_checkpoint_refuses_cpu_resume_and_records_cuda_in_audit(tmp_path) -> None:
    data = np.random.default_rng(15).integers(0, 2, (20, 12))
    path = tmp_path / "gpu-sweep.ckpt"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with MultiGPUExecutor(devices=["cuda:0"]) as pool:
            selector = SiGMoiDSelector(
                [2, 3],
                alpha_range=(0.3,),
                n_repeats=2,
                max_iter=10,
                random_state=0,
                executor=pool,
                checkpoint=path,
                audit=True,
            ).fit(data)
    assert selector.audit_trail_["settings"]["device"] == "cuda"

    state = torch.load(path, weights_only=True)
    assert state["fingerprint"]["device"] == "cuda"
    state["rows"] = state["rows"][:2]
    torch.save(state, path)

    with pytest.raises(ValueError, match="different sweep"):
        SiGMoiDSelector(
            [2, 3],
            alpha_range=(0.3,),
            n_repeats=2,
            max_iter=10,
            random_state=0,
            checkpoint=path,
        ).fit(data)
