# Interacting with a model

The API allows for:

- build/estimate models
- query models for statistics (e.g., goodness-of-fit statistics), components (parameter estimates)
- export model estimates

## Core Functionality

```@docs
Econometrics
EconometricModel
EconometricsMLJModel
EconometricsMLJRegressor
```

## Statistical/Regression Model Abstraction

```@docs
aic
aicc
bic
r2
adjr2
mss
rss
deviance
nulldeviance
loglikelihood
nullloglikelihood
coef
dof
dof_residual
coefnames
coeftable(::EconometricModel)
islinear
informationmatrix
vcov(::EconometricModel)
stderror(::EconometricModel, ::Econometrics.VCE)
confint(::EconometricModel)
hasintercept
isfitted
fit
fit!
response
meanresponse
fitted
predict
modelmatrix
residuals
leverage
nobs
weights
```

## Estimators

```@docs
BetweenEstimator
RandomEffectsEstimator
Econometrics.VCE
```

## Formula Components
```@docs
absorb
```
