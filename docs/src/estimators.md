# Estimators

## The Basics

Regression analysis assumes a model for the data generation process of some outcome. For example, the [Mincer earnings function](https://doi.org/10.1086/258055) assumes that earnings are a function of schooling and experience.

```math
\begin{equation}
\begin{aligned}
  \ln(\text{wage}) &= \beta_{0} + \beta_{1}\text{ schooling} + \beta_{2}\text{ experience} + \beta_{3}\text{ (experience)}^{2} + \varepsilon\\\\
  \varepsilon &\sim \mathcal{N}\left(\mu, \sigma^{2}\right)
\end{aligned}
\end{equation}
```

The response variable, earnings, is usually log-normal distributed (Clementi and Gallegati [2005](https://doi.org/10.1007/88-470-0389-X_1)). In addition, earnings are non-negative and assuming the sample has positive earnings a useful transformation is to take the natural log-normal distributed response. Schooling is commonly measured in years of schooling and experience as the number of years in the labor market. The model assumes a polynomial relationship between years of experience and the log of earnings of degree two.

How could we use Econometrics.jl to analyze such a model?

We can use the RDatasets package for accessing various example datasets.

The following line loads packages for the tutorial.

```@example estimators
using CSV, DataFrames, RDatasets, Econometrics
```

We can load the PSID dataset from the Ecdat R package.

```@example estimators
data = RDatasets.dataset("Ecdat", "PSID")
data = data[data.Earnings .> 0 .&
            data.Kids .< 98,:] # Only those with earnings and valid number of kids
first(data, 5)
```

Baseline model

```@example estimators
model = fit(EconometricModel, # Indicates the default model
            @formula(log(Earnings) ~ Educatn + Age + Age^2), # formula
            data)
```

### Frequency weights

We can also specify observation weights,

```@example estimators
model = fit(EconometricModel,
            @formula(log(Earnings) ~ Educatn + Age + Age^2),
            data,
            wts = :PersNum, # frequency weights
            )
```

### Categorical variables

Categorical variables can be passed through a contrast or if the feature is coded as a categorical variables it will be handled as categorical.

```@example estimators
model = fit(EconometricModel,
            @formula(log(Earnings) ~ Educatn + Age + Age^2 + Kids),
            data,
            wts = :PersNum,
            contrasts = Dict(:Kids => DummyCoding()))
```

### Absorbing features

If one only care about the estimates of a subset of features and controls such as number of kids (as categorical), one can absorb those features,

```@example estimators
model = fit(EconometricModel,
            @formula(log(Earnings) ~ Educatn + Age + Age^2 + absorb(Kids)),
            data,
            wts = :PersNum)
```

### Variance Covariance Estimators

Various variance-covariance estimators are available for continous response models.

For example,

```@example estimators
vcov(model, HC0)
```

```@example estimators
vcov(model, HC1)
```

```@example estimators
vcov(model, HC2)
```

```@example estimators
vcov(model, HC3)
```

```@example estimators
vcov(model, HC4)
```

## Longitudinal Data

Longitudinal data is when a sample contains repeated measurements of the unit of observation. This kind of data allows for various estimators that make use of such a structure.

Example,

```@example estimators
data = RDatasets.dataset("Ecdat", "Crime") |>
  (data -> select(data, [:County, :Year, :CRMRTE, :PrbConv, :AvgSen, :PrbPris]))
first(data, 5)
```

### The Between estimator

```@example estimators
model = fit(BetweenEstimator, # Indicates the between estimator
            @formula(CRMRTE ~ PrbConv + AvgSen + PrbPris),
            data,
            panel = :County)
```

### The Within estimator (Fixed Effects)

```@example estimators
model = fit(EconometricModel,
            @formula(CRMRTE ~ PrbConv + AvgSen + PrbPris + absorb(County)),
            data)
```

Absorbing the panel and temporal indicators

```@example estimators
model = fit(EconometricModel,
            @formula(CRMRTE ~ PrbConv + AvgSen + PrbPris + absorb(County + Year)),
            data)
```

### The random effects model à la Swamy-Arora

```@example estimators
model = fit(RandomEffectsEstimator, # Indicates the random effects estimator
            @formula(CRMRTE ~ PrbConv + AvgSen + PrbPris),
            data,
            panel = :County,
            time = :Year)
```

## Instrumental Variables

Instrumental variables models are estimated using the 2SLS estimator.

```@example estimators
model = fit(RandomEffectsEstimator,
            @formula(CRMRTE ~ PrbConv + (AvgSen ~ PrbPris)),
            data,
            panel = :County,
            time = :Year)
```

## Nominal Response Models

```@example estimators
data = CSV.read(joinpath(pkgdir(Econometrics), "data", "insure.csv"), DataFrame) |>
   (data -> select(data, [:insure, :age, :male, :nonwhite, :site])) |>
   dropmissing |>
   (data -> transform!(data, [:insure, :site] .=> categorical, renamecols = false))
first(data, 5)
```

The model automatically detects that the response is nominal and uses the correct model.

```@example estimators
model = fit(EconometricModel,
            @formula(insure ~ age + male + nonwhite + site),
            data,
            contrasts = Dict(:insure => DummyCoding(base = "Uninsure")))
```

## Ordinal Response Models

```@example estimators
data = RDatasets.dataset("Ecdat", "Kakadu") |>
       (data -> select(data, [:RecParks, :Sex, :Age, :Schooling]))
data.RecParks = convert(Vector{Int}, data.RecParks)
data.RecParks = levels!(categorical(data.RecParks, ordered = true, compress = true), collect(1:5))
first(data, 5)
```

The model automatically detects that the response is ordinal and uses the correct model.

```@example estimators
model = fit(EconometricModel,
            @formula(RecParks ~ Age + Sex + Schooling),
            data)
```
