# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- BSD-3-Clause license and expanded package-index metadata.
- Project skeleton: `src/binaria` package layout, test suite layout, and
  community/distribution scaffolding (`CITATION.cff`, `CONTRIBUTING.md`,
  `CODE_OF_CONDUCT.md`, `container/Apptainer.def`, `benchmarks/`).
- Dev tooling: `ruff`, `mypy --strict`, `pytest`, `pytest-cov`, `hypothesis`,
  `import-linter`, and `pre-commit`, configured in `pyproject.toml` and wired
  through `uv run` so pre-commit hooks use the same locked versions as CI.
- `ci.yml`: a lint/typecheck job (ruff, mypy --strict, import-linter) and a
  pytest matrix (Ubuntu x Python 3.11/3.12/3.13, plus one macOS and one
  Windows smoke test on the newest version).
- Issue and pull request templates, following conventions from scikit-learn,
  scvi-tools, and scanpy.
- Optional JSON decision trails and per-fit timing for auditable model selection.
- CUDA regression tests and reproducible CPU/CUDA performance microbenchmarks.
- Fitted `n_features_in_` metadata for estimators and selectors, including loaded models.

### Changed

- Model selection now selects directly by best mean score across repeats
  (maximum mean held-out log-likelihood by default, or minimum mean AIC/BIC);
  paired tests, the one-SD parsimony rule, and their `test`/`fdr`/window
  outputs were removed, and `n_repeats >= 1` is allowed for all criteria.
- Restricted model-selection criteria to the three implemented names instead
  of exposing a criterion object that could not supply custom scoring logic.
- Canonicalization uses reduced QR and a compact SVD instead of a dense product SVD.
- Binary validation uses a linear predicate before dtype conversion.
- Unobserved unregularized sweeps skip unused intermediate objective measurements.
- Joint fitting and frozen-energy inference share an optimization loop; selection
  scoring, worker jobs, and checkpoints have separate private modules.
- Built-in executors stream completions and checkpoint each fit without repeat barriers.

### Fixed

- Checkpoint resume restores the full seed schedule, including unseeded sweeps.
  Legacy unseeded checkpoints without a schedule are rejected.
- Nonfinite fits and selection scores raise `FloatingPointError` instead of
  yielding a candidate with a NaN score.
- Persistent workers retain only the current dataset in their cache.
- Unregularized diagnostics report actual factor norms; model saves preserve
  saturation histories.
- Complex input is rejected before coercion, and dtype narrowing cannot make
  invalid data appear binary.
- Canonicalization supports overcomplete factors by padding excess components with zeros.
