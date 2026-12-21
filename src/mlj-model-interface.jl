"""
    EconometricsMLJModel(; model, formula, label, contrasts = nothing)

Probabilistic MLJ adapter for nominal and ordinal response models.
Predictions are categorical distributions retaining the training target's pool.
Use [`EconometricsMLJRegressor`](@ref) for continuous responses.
"""
mutable struct EconometricsMLJModel{M, C, F, L} <: Probabilistic
    contrasts::C
    formula::F
    label::L
end

"""
    EconometricsMLJRegressor(; model = EconometricModel, formula, label, contrasts = nothing)

Deterministic MLJ adapter for linear models, including structural 2SLS
predictions using observed endogenous regressors.
"""
mutable struct EconometricsMLJRegressor{M, C, F, L} <: MLJModelInterface.Deterministic
    contrasts::C
    formula::F
    label::L
end

function EconometricsMLJRegressor(; model::Type{M} = EconometricModel,
                                   contrasts::C = nothing,
                                   formula::F,
                                   label::L) where {M, C, F, L}
    EconometricsMLJRegressor{M, C, F, L}(contrasts, formula, label)
end

function EconometricsMLJModel(;model::Type{M},
                               contrasts::C = nothing,
                               formula::F,
                               label::L) where M where C where F where L
    return EconometricsMLJModel{M, C, F, L}(contrasts, formula, label)
end

function _merge_X_and_y(X, # X must be a table
                        y::AbstractVector,
                        label)
    return merge(columntable(X), NamedTuple{(label,)}((y,)))
end

function MLJModelInterface.fit(model::Union{EconometricsMLJModel{M}, EconometricsMLJRegressor{M}},
                               verbosity::Int,
                               X, # X must be a table
                               y::AbstractVector,
                               w = nothing,
                               ) where M
    contrasts = model.contrasts
    formula = model.formula
    label = model.label
    data = _merge_X_and_y(X, y, label)
    if w !== nothing
        weight_column = gensym(:weights)
        data = merge(data, NamedTuple{(weight_column,)}((w,)))
        options = (; wts = weight_column)
    else
        options = NamedTuple()
    end
    if contrasts === nothing
        fitted_model = fit(M, formula, data; options...)
    else
        fitted_model = fit(M, formula, data; contrasts = contrasts, options...)
    end
    if model isa EconometricsMLJRegressor
        fitted_model.estimator isa LinearModelEstimators ||
            throw(ArgumentError("EconometricsMLJRegressor requires a continuous response."))
        fitresult = fitted_model
    else
        fitted_model.estimator isa Union{NominalResponse, OrdinalResponse} ||
            throw(ArgumentError("Use EconometricsMLJRegressor for a continuous response."))
        fitresult = (model = fitted_model, pool = first(y))
    end
    cache = nothing
    report = NamedTuple{}()
    return (fitresult, cache, report)
end

function clean!(model::Union{EconometricsMLJModel, EconometricsMLJRegressor})
    warning = ""
    return warning
end

function MLJModelInterface.predict(model::EconometricsMLJModel,
                                   fitresult,
                                   Xnew, # Xnew must be a table
                                   )
    probabilities = predict(fitresult.model, Xnew)
    MLJModelInterface.UnivariateFinite(
        fitresult.model.estimator.categories,
        probabilities;
        pool = fitresult.pool,
    )
end

MLJModelInterface.predict(model::EconometricsMLJRegressor, fitresult, Xnew) =
    predict(fitresult, Xnew)

MLJModelInterface.input_scitype(::Type{<:Union{EconometricsMLJModel, EconometricsMLJRegressor}}) =
    MLJModelInterface.Table
MLJModelInterface.target_scitype(::Type{<:EconometricsMLJModel}) =
    AbstractVector{<:MLJModelInterface.Finite}
MLJModelInterface.target_scitype(::Type{<:EconometricsMLJRegressor}) =
    AbstractVector{MLJModelInterface.Continuous}
MLJModelInterface.supports_weights(::Type{<:Union{EconometricsMLJModel, EconometricsMLJRegressor}}) =
    true
