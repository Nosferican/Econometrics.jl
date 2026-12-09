# v0.3.0 (unreleased)

## Breaking changes

- Require Julia 1.13 or later, up from Julia 1.11.
- Use `EconometricsMLJRegressor` for continuous MLJ targets.
  `EconometricsMLJModel` now handles nominal and ordinal classification only;
  its internal fit result also retains the training target's categorical pool.
- Update dependency compatibility, including Optim 2 and StatsFuns 2.

## Features

- Add Tables-compatible `predict(model, newdata)` for linear, multinomial, and
  ordinal models, reusing fitted transformations, contrasts, and retained columns.
- Add structural 2SLS prediction using observed endogenous regressors without
  requiring instruments in new data.
- Add structural (`xb`) new-data prediction for panel and absorbed-effects
  models, excluding group-specific effects. Existing `predict(model)` behavior
  remains unchanged.
- Add deterministic MLJ regression, categorical-distribution prediction,
  target-pool preservation, and working cross-validation.

## Bug fixes

- Restore formatted coefficient tables for linear, multinomial, and ordinal
  model displays with current StatsBase.
- Evaluate ordinal likelihoods in log space with ForwardDiff derivatives,
  check optimizer convergence, and transform threshold covariance at the optimum.
- Replace the unfinished linear `adjr2` implementation with adjusted R-squared.
  IV and no-intercept models continue to return `NaN`.
- Detect intercepts from fitted predictor terms, including explicit `0` and
  `-1` formulas, when computing linear-model statistics.
- Select independent instruments with pivoted QR and check identification after
  removing redundant instruments across linear fitting paths.
- Bound fixed-effects alternating projections to 10,000 sweeps and check
  convergence over a complete sweep, raising `ConvergenceException` on failure.
- Forward supplied frequency weights through MLJ fitting.

## Miscellaneous

- Remove Parameters in favor of native Julia destructuring.
- Remove unused direct JLLWrappers and CompilerSupportLibraries_jll dependencies.
- Use an explicit test project and Julia package workspace.
- Replace Weave documentation with Documenter HTML examples and shared doctests;
  remove the Quarto development tooling.
- Configure Linux, Windows, and macOS CI, tagged-release builds, and documentation
  deployment permissions and credentials.
- Add regression tests for new-data prediction, adjusted R-squared, redundant
  and insufficient instruments, and fixed-effects convergence.

## Migration

- Upgrade Julia before updating to 0.3.
- Use `EconometricsMLJRegressor(formula = ..., label = ...)` for continuous MLJ
  targets, and `EconometricsMLJModel(model = EconometricModel, formula = ...,
  label = ...)` for categorical targets.
- Qualify prediction calls when using both APIs:
  `Econometrics.predict(fitted_model, newdata)` versus
  `MLJBase.predict(machine, newdata)`.

# v0.2.8

## Features

## Bug fixes

## Miscellaneous

- Updated compat for deps

# v0.2.6

## Features

## Bug fixes

## Miscellaneous

- Updated compat for deps

# v0.2.5

## Features

- Using TableOperations.jl

## Bug fixes

## Miscellaneous

- Updated compat for deps
- Updated C.I.

# v0.2.4

## Features

## Bug fixes

## Miscellaneous

- Updated compat for deps

# v0.2.3

## Features

## Bug fixes

- Special terms in functions like `poly` were not handled properly

## Miscellaneous

- Updated compat for deps

# v0.2.2

## Features

## Bug fixes

## Miscellaneous

- Now supports Julia LTS release.
- Added Zenodo.

# v0.2.0

## Features

- Dropped DataFrames requirement in favor of the Tables.jl API ([#13](https://github.com/Nosferican/Econometrics.jl/pull/13))
- Improved the documentation.

## Bug fixes

- Pretty print for the formula ([#8](https://github.com/Nosferican/Econometrics.jl/issues/8))
- Fixed issue with the ordinal response model ([#19](https://github.com/Nosferican/Econometrics.jl/pull/19))
- Fixed outdated docstrings

## Miscellaneous

- Added Windows (x86 and x64 architecture) to the continuous integration test matrix ([commit](https://github.com/Nosferican/Econometrics.jl/commit/969ea35d3f65c401bbf941c0038a3c39f88e9afd))
- Paper and docs incorporated the feedback from the peer-review process (JuliaCon proceedings)

# v0.1.0

Initial public release (beta)
