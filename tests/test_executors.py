import numpy as np
import pytest
import torch

from binaria.executors import (
    MultiGPUExecutor,
    SerialExecutor,
    available_devices,
    current_device,
)
from binaria.selection import SiGMoiDSelector


def _synthetic_binary(n_samples: int, n_features: int, true_k: int, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    beta = torch.randn(n_samples, true_k, dtype=torch.float64)
    energy = torch.randn(true_k, n_features, dtype=torch.float64)
    return torch.bernoulli(torch.sigmoid(-(beta @ energy)))


def _double(value: int) -> int:
    # Module level so it survives pickling to a worker.
    return value * 2


# --- the protocol ---------------------------------------------------------


def test_serial_executor_preserves_job_order() -> None:
    assert SerialExecutor().map(_double, [3, 1, 2]) == [6, 2, 4]


def test_executors_return_an_empty_list_for_no_jobs() -> None:
    assert SerialExecutor().map(_double, []) == []
    with MultiGPUExecutor(devices=["cpu"]) as executor:
        assert executor.map(_double, []) == []


def test_available_devices_is_never_empty() -> None:
    assert available_devices()


def test_current_device_is_none_in_the_main_process() -> None:
    # Not an oversight: "nobody pinned you" is how the job function knows
    # to fall back to the selector's own device setting.
    assert current_device() is None


def test_multigpu_executor_rejects_a_degenerate_configuration() -> None:
    with pytest.raises(ValueError, match="at least one device"):
        MultiGPUExecutor(devices=[])
    with pytest.raises(ValueError, match="max_workers must be >= 1"):
        MultiGPUExecutor(devices=["cpu"], max_workers=0)


def test_max_workers_caps_the_device_list() -> None:
    executor = MultiGPUExecutor(devices=["cpu", "cpu", "cpu"], max_workers=2)
    assert executor.devices == ["cpu", "cpu"]


# --- the parallel path ----------------------------------------------------


def test_multigpu_executor_runs_jobs_in_worker_processes() -> None:
    with MultiGPUExecutor(devices=["cpu", "cpu"]) as executor:
        assert executor.map(_double, list(range(20))) == [v * 2 for v in range(20)]


def test_pool_is_reused_across_map_calls() -> None:
    with MultiGPUExecutor(devices=["cpu"]) as executor:
        executor.map(_double, [1])
        first = executor._pool
        executor.map(_double, [2])
        assert executor._pool is first
    assert executor._pool is None  # and shutdown releases it


# --- the property the whole design rests on -------------------------------


def test_parallel_sweep_is_bit_identical_to_serial() -> None:
    data = _synthetic_binary(40, 24, true_k=2).numpy()

    def run(executor: object) -> SiGMoiDSelector:
        selector = SiGMoiDSelector(
            [2, 3, 4],
            alpha_range=(0.0, 0.5),
            n_repeats=3,
            max_iter=40,
            random_state=0,
            executor=executor,  # type: ignore[arg-type]
        )
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return selector.fit(data)

    serial = run(SerialExecutor())
    with MultiGPUExecutor(devices=["cpu", "cpu"]) as pool:
        parallel = run(pool)

    for column in serial.cv_results_:
        left, right = serial.cv_results_[column], parallel.cv_results_[column]
        if column == "fit_time":
            assert bool((left > 0.0).all())
            assert bool((right > 0.0).all())
            continue
        if left.dtype.kind == "f":
            # Exact, not approximate: same seeds, same order, same maths.
            assert np.array_equal(left, right), column
        else:
            assert list(left) == list(right), column

    assert serial.best_n_components_ == parallel.best_n_components_
    assert serial.best_alpha_ == parallel.best_alpha_
    assert serial.best_score_ == parallel.best_score_
    assert serial.n_repeats_ == parallel.n_repeats_


def test_default_executor_is_serial_and_leaves_no_staging_behind() -> None:
    # The serial path must not write the matrix to disk at all -- staging
    # exists only to keep jobs small when they cross a process boundary.
    import tempfile
    from pathlib import Path

    before = {p.name for p in Path(tempfile.gettempdir()).glob("binaria-sweep-*")}
    selector = SiGMoiDSelector([2, 3], alpha_range=(0.0,), n_repeats=2, max_iter=20, random_state=0)
    assert selector.executor is None
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        selector.fit(_synthetic_binary(30, 16, true_k=2).numpy())

    after = {p.name for p in Path(tempfile.gettempdir()).glob("binaria-sweep-*")}
    assert after == before


def _wait_for_release(job: tuple[str, str]) -> str:
    import time
    from pathlib import Path

    name, release = job
    if name == "slow":
        deadline = time.monotonic() + 20
        while not Path(release).exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("stream did not deliver the fast job before the slow job")
            time.sleep(0.01)
    return name


def test_stream_delivers_completed_jobs_without_waiting_for_earlier_jobs(tmp_path) -> None:
    from binaria.executors import _iter_results

    release = tmp_path / "release"
    with MultiGPUExecutor(devices=["cpu", "cpu"]) as pool:
        stream = _iter_results(pool, _wait_for_release, [("slow", str(release)), ("fast", "")])
        try:
            assert next(stream) == (1, "fast")
        finally:
            release.touch()
        assert list(stream) == [(0, "slow")]


def test_custom_map_only_executor_remains_supported() -> None:
    from binaria.executors import _iter_results

    class CustomExecutor:
        def map(self, fn, jobs):
            return [fn(job) for job in jobs]

    assert list(_iter_results(CustomExecutor(), _double, [3, 1, 2])) == [(0, 6), (1, 2), (2, 4)]


def _fail_on_target(job: tuple[int, str]) -> int:
    from pathlib import Path

    index, marker_dir = job
    (Path(marker_dir) / f"started-{index}").touch()
    if index == 1:
        raise RuntimeError("worker boom")
    return index * 10


def test_parallel_failure_preserves_batch_success_without_submitting_extra_jobs(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import Future

    import binaria.executors as executors

    # Deterministic check: when wait() returns a batch containing both a
    # succeeded future and a failed future, the succeeded result is yielded
    # and no replacement job is submitted before raising the failure.
    submitted: list[int] = []

    class FakePool:
        def submit(self, fn, job):  # type: ignore[no-untyped-def]
            del fn
            submitted.append(job)
            future: Future[int] = Future()
            if job == 1:
                future.set_exception(RuntimeError("batch boom"))
            else:
                future.set_result(job * 10)
            return future

    pool = MultiGPUExecutor(devices=["cpu"])
    monkeypatch.setattr(pool, "_ensure_pool", lambda: FakePool())
    monkeypatch.setattr(executors, "wait", lambda pending, **_: (set(pending), set()))

    stream = pool._iter_completed(_double, [0, 1, 2, 3])
    assert next(stream) == (0, 0)
    with pytest.raises(RuntimeError, match="batch boom"):
        next(stream)
    # Initial window for 1 device is 2 jobs (0 and 1); job 2 must never be submitted.
    assert submitted == [0, 1]

    # End-to-end check with real spawned worker processes.
    delivered: list[tuple[int, int]] = []
    with MultiGPUExecutor(devices=["cpu", "cpu"]) as real_pool:
        with pytest.raises(RuntimeError, match="worker boom"):
            for item in real_pool._iter_completed(
                _fail_on_target, [(index, str(tmp_path)) for index in range(6)]
            ):
                delivered.append(item)
    assert all(index != 1 for index, _ in delivered)
