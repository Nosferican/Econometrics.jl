# Getting Started

## Installation

Econometrics.jl is registered with the Julia's General registry.

For installing the package, users can use Julia's package manager.

```
using Pkg; Pkg.add("Econometrics") # one alternative
]add Econometrics # same as the line above
```

The package manager will automatically resolve which release version for Econometrics.jl is compatible with the environment in use.

Version 0.3 requires Julia 1.13 or later. Environments constrained to Julia
1.11 or 1.12 should remain on a compatible 0.2 release.

The package manager allows for other experiences such as using the development version of the package through

```
]add Econometrics#master
```

## Data

Econometrics.jl relies on users being able to pass in data for estimating the various models. This package allows for data to be passed through any tabular representation that implements the [Tables.jl](https://github.com/JuliaData/Tables.jl) API. For example, a `DataFrame` from [DataFrames.jl](https://github.com/JuliaData/DataFrames.jl) is a common solution for in-memory tabular data that implements the Tables.jl API.

The second assumption Econometrics.jl makes about the data is that categorical data uses the [CategoricalArrays.jl](https://github.com/JuliaData/CategoricalArrays.jl) representations (i.e., `AbstractCategoricalVector`, `CategoricalValue`).

Lastly, the package currently assumes in-memory data.

Ordinal logistic regression uses Optim.jl 2 with ForwardDiff automatic
differentiation. Its likelihood is evaluated in log space to avoid subtracting
nearly equal cumulative probabilities. A fit that does not converge raises a
`ConvergenceException`.

Absorbed fixed effects use alternating projections, with convergence checked
over complete sweeps. Failure to converge within 10,000 sweeps raises a
`ConvergenceException` rather than iterating indefinitely.

## Specifying a Model

Statistical models use a formula with formulae syntax to specify the relation among the various features. For example, Econometrics.jl uses the following syntax

```
modelformula = @formula(response ~ exogenous + (endogenous ~ instruments) + absorb(high_dimensional_controls))
```

where the left-hand side is the response and the right-hand side has

- exogenous variables
- potentially endogenous features and additional instruments
- high dimensional controls

```jldoctest
julia> using Econometrics

julia> @formula(y ~ x) isa Econometrics.FormulaTerm
true
```

Formulas also allow for passing special terms such as interactions and special terms (e.g., `lag`, `lead`, `poly`). These have limited support at the moment.

For more information on the formulae implementation see [StatsModels.jl](https://github.com/JuliaStats/StatsModels.jl).

## Statistical Model API

Econometrics.jl implements a subset of the abstraction for statistical models provided by [StatsBase.jl](https://github.com/JuliaStats/StatsBase.jl). This API allows for a consistent API across the statitics ecosystem. It is common practice for various packages to implement different models/estimators. However, these can interacted uniformly with similar syntax.

### Estimating a model

```
model = fit(ModelType, # package specific type
            formula, # @formula(lhs ~ rhs)
            data, # a table
            args..., # model or fitting specific arguments
            kwargs... # model or fitting specific keyword arguments
            )
```

or

```
model = ModelType(formula, data, args...; kwargs...)
fit!(model, args..., kwargs...)
coeftable(model, args..., kwargs...)
```

### Predicting new observations

Pass any Tables.jl-compatible table to `predict(model, newdata)`. The response
column is not needed. Prediction reuses the fitted formula transformations,
categorical contrasts and retained columns; it does not fit a new schema.
Missing required values and previously unseen categorical levels raise errors.

```@example prediction
using Econometrics
data = (y = [2.0, 4.1, 5.9, 8.0], x = [1.0, 2.0, 3.0, 4.0])
model = fit(EconometricModel, @formula(y ~ x), data)
predict(model, (x = [2.5, 5.0],))
```

Linear models return a vector. Multinomial and ordinal logistic models return
an observations-by-categories probability matrix, with columns ordered as
`model.estimator.categories`.

For 2SLS models, predictions use the observed endogenous regressors and the
second-stage coefficients, not first-stage projections. For example, a model
with formula `y ~ x + (d ~ z)` needs only `x` and `d` in new data, not `y` or `z`.

New-data predictions for between, random-effects and absorbed fixed-effects
models follow Stata's default `xb` convention: use the fitted intercept and
regressor coefficients, excluding group-specific effects. Neither panel
identifiers nor absorbed variables are needed unless they also appear as
regressors. This differs from `predict(model)` without new data, which retains
the existing fitted-sample behavior and panel transformations.

### MLJ prediction

Use `EconometricsMLJRegressor(formula = @formula(y ~ x), label = :y)` for
deterministic linear predictions, including 2SLS formulas. Use
`EconometricsMLJModel(model = EconometricModel, formula = @formula(y ~ x), label = :y)`
for nominal or ordered categorical targets. Its predictions are MLJ categorical
distributions, with the original target pool preserved, including zero probability
for target levels absent from the fitting sample.

When migrating from 0.2, use `EconometricsMLJRegressor` instead of
`EconometricsMLJModel` for continuous targets. The latter is a probabilistic
classifier, not a linear regressor.

The statistical-model and MLJ prediction APIs are separate functions. When
using both packages, call `Econometrics.predict(fitted_model, newdata)` for a
core fitted model and `MLJBase.predict(machine, newdata)` for an MLJ machine
to avoid an ambiguous unqualified `predict` import.
