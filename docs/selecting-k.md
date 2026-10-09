# Interpreting model selection

`SiGMoiDSelector` evaluates candidate values of `k` and, optionally, L2
regularization strengths. The selector is implemented, but its ability to
recover an appropriate latent dimension has not yet been evaluated
experimentally.

## Inspect the result

```python
selector = SiGMoiDSelector([2, 3, 4, 6, 8]).fit(x)

selector.best_n_components_
selector.best_alpha_
selector.selection_rule_
selector.eligible_n_components_
selector.selection_threshold_
selector.cv_results_["converged"]
```

For held-out likelihood, each candidate's score is its mean log-likelihood per
held-out entry across repeats. The score leader has the highest mean. The
selector keeps every cell whose mean is within **one population standard
deviation of the leader's repeat scores** and picks the smallest `k` in that
set, then the largest `alpha`. This is a parsimony rule, not a statistical test
or a confidence interval. AIC and BIC are retained for legacy comparisons:
they use the lowest mean criterion score and apply parsimony only to exact ties.

| Field | Meaning |
| --- | --- |
| `selection_rule_ == "best_score"` | The selected cell also has the best mean score. |
| `selection_rule_ == "parsimony"` | A simpler eligible cell was selected. |
| `eligible_n_components_` | Component counts inside the selection window. |
| `selection_threshold_` | Best mean held-out score minus its standard deviation; for AIC/BIC, the best mean score. |
| `cv_results_["converged"]` | Whether the configured `stopping_rule` stayed below `tol` for `patience` consecutive checks before `max_iter`. |

These are descriptions of the implemented procedure, not evidence that the
selected value is correct for a particular dataset. Inspect `cv_results_` and
`summary_`, and be cautious when fits have not converged.

Numerical divergence is a separate failure: nonfinite objectives or scores
raise `FloatingPointError` instead of participating in selection. The error
identifies the failed candidate, repeat, and seeds. Reduce the learning rate
or use float64 before retrying.

## Regularization

For held-out likelihood, the default alpha grid is
`(0.0, 0.03, 0.1, 0.3, 1.0, 3.0)`. Pass an explicit `alpha_range` to change it,
or `alpha_range=(0.0,)` to evaluate only the unpenalized objective.

For separable data, an unpenalized Bernoulli likelihood may approach its
supremum as the factor magnitudes grow rather than attain a finite maximizer.
A positive L2 penalty makes the objective coercive, so it attains a finite
maximizer. This mathematical property does not establish which alpha is
appropriate for real data; the current default grid is provisional.

## Repeats

The selector runs `n_repeats` fits per cell. Held-out likelihood requires at
least two repeats; AIC/BIC allow one. Each held-out repeat draws a fresh block
and initialization. A block is shared across candidates within a repeat so
scores are evaluated on the same entries, but no pairwise significance test
is performed. More repeats can stabilize the mean and standard deviation at
additional compute cost.

## Current limitations

- No recovery, accuracy, or stability results are currently reported. Local
  [implementation microbenchmarks](performance.md) measure execution overhead.
- Optimizer convergence does not by itself validate the selected component
  count.
- The one-standard-deviation window is a heuristic. It does not imply that
  eligible candidates have equal performance or identify the true rank.
- A selection at either edge of the candidate grid leaves behavior outside the
  grid unknown.

## Keep a decision paper trail

Enable audit mode when the selected value must be reconstructable:

```python
selector = SiGMoiDSelector(
    [2, 3, 4, 6, 8],
    audit=True,
).fit(x)
selector.save_audit("selection-audit.json")
```

The JSON contains the resolved grid and settings, a digest of the input
matrix, every fit's seeds and scores, convergence, aggregate rankings, the
selection threshold, per-fit and aggregate training times, eligible
candidates, and the exact rule that produced the selected `(k, alpha)` pair.
It contains no copy of the input matrix itself.
