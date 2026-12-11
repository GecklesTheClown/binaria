# Binaria

Binaria is an independent Python/PyTorch implementation of the published
**SiGMoiD** equations (Zhao, Plata & Dixit, 2021):

```text
π = σ(−βE)
```

It provides a scikit-learn-style estimator for binary matrix factorization
and utilities for selecting the number of components.

> [!CAUTION]
> Binaria is pre-release software. Its numerical defaults and model-selection
> behavior have not yet been evaluated experimentally. Treat fitted models and
> selected component counts as provisional, and inspect the reported
> convergence diagnostics.

## Install

Binaria is not yet on PyPI. From a checkout:

```bash
uv sync
```

To add Binaria to another uv project:

```bash
uv add git+https://github.com/GecklesTheClown/binaria.git
```

Python 3.11 or newer is required. CUDA devices are supported but optional.

## Quick start

```python
import numpy as np
from binaria import SiGMoiD, SiGMoiDSelector

x = np.load("data.npy")  # (n_samples, n_features), entries in {0, 1}

model = SiGMoiD(n_components=4).fit(x)
model.components_  # (n_components, n_features)
model.embedding_  # (n_samples, n_components)

selector = SiGMoiDSelector([2, 3, 4, 6, 8], audit=True).fit(x)
selector.best_n_components_
selector.best_alpha_
selector.cv_results_["converged"].mean()
selector.save_audit("results/selection-audit.json")
```

SQUAREM-accelerated majorization-minimization (`optimizer="squarem"`,
learning-rate-free) is the default optimizer, together with a per-feature
log-odds intercept (`fit_intercept=True`, so `π = σ(−βE + intercept)`) and
`alpha=0.03`. Pass `fit_intercept=False` for the zero-intercept paper
formulation. Adam (`optimizer="adam"`, default `learning_rate=0.1`) and
full-batch SGD with zero momentum are also available; set SGD's learning rate
explicitly because the default rate is intended for Adam:

```python
sgd_model = SiGMoiD(
    n_components=4,
    optimizer="sgd",
    learning_rate=1e-4,
).fit(x)
```

SGD is plain gradient ascent over the entire matrix, not minibatch training.
The optimizer setting also applies to `transform()`, `score()`, and selector
fits. The shown `1e-4` is illustrative, not a validated or universally safe
recommendation; stable rates depend on matrix shape.

For optimization diagnostics, attach an opt-in history callback:

```python
from binaria import History, SiGMoiD

model = SiGMoiD(
    n_components=4,
    alpha=0.1,
    callbacks=[History(every=10, diagnostics=True)],
).fit(x)

history = model.history_.as_dict()
```

This records the training likelihood, penalized objective, factor norms,
maximum absolute logit, and probability-saturation fractions over time. See
[Optimization diagnostics](docs/diagnostics.md) for definitions and plotting.
By default, convergence requires 100 consecutive iterations with relative
penalized-objective change below `tol=1e-6`.

An energy-normalized objective-gradient statistic is also available for
gradient-based optimizers (`optimizer="adam"` or `"sgd"`). With `alpha=0`, it
reduces to the original authors' likelihood-gradient rule:

```python
authors_stopping_rule = SiGMoiD(
    n_components=4,
    optimizer="sgd",
    learning_rate=1e-4,
    alpha=0.0,
    fit_intercept=False,
    stopping_rule="energy_gradient",
    tol=1e-3,
    patience=1,
).fit(x)
```

This changes only the stopping decision; choose the optimizer, learning rate,
initialization, and iteration budget separately when comparing procedures.

`best_n_components_` is always populated. Read it together with `summary_` and
the convergence values in `cv_results_`. See [Interpreting model
selection](docs/selecting-k.md).

## Parallel sweeps

```python
from binaria import SiGMoiDSelector
from binaria.executors import MultiGPUExecutor

with MultiGPUExecutor() as pool:
    selector = SiGMoiDSelector(
        [2, 3, 4, 6, 8],
        executor=pool,
        checkpoint="results/sweep.ckpt",
    ).fit(x)
```

`MultiGPUExecutor` uses the visible CUDA devices. A checkpoint lets an
interrupted sweep reuse completed fits. See
[`examples/multi_gpu_sweep.py`](examples/multi_gpu_sweep.py) for a complete
script.

The checkpoint saves the complete initialization and partition seed schedule
before fitting, including when `random_state=None`. Resuming therefore preserves
the original experiment. Older checkpoints without a seed schedule can only be
resumed when they used an explicit `random_state`.

Built-in executors save each completed fit immediately. Parallel workers can
start the next repeat without waiting for every fit in the previous repeat;
the final results retain their deterministic repeat-and-candidate order.
Custom executors implementing only `map` remain supported and checkpoint their
results after that call returns.

## Documentation

NumPy input uses the CPU unless `device` is set. A PyTorch tensor stays on
its existing device.

The documentation is in [`docs/`](docs/index.md) and can be built with:

```bash
uv run mkdocs build --strict
```

See [Local performance measurements](docs/performance.md) for CPU and CUDA
microbenchmarks and instructions for repeating them on your hardware.

## Citing

Please cite the [original SiGMoiD paper](https://doi.org/10.1371/journal.pcbi.1009275)
and the software metadata in [`CITATION.cff`](CITATION.cff).

## License

Binaria is distributed under the [BSD 3-Clause License](LICENSE).
