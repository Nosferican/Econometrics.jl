using Econometrics, Test
using Econometrics: ConvergenceException
using CSV, CategoricalArrays, DataFrames
using MLJBase: MLJBase
using MLJModelInterface: MLJModelInterface

include("TestDatasets.jl")
using .TestDatasets: dataset
import .TestDatasets

for file in [
    "exceptions",
    "linear_models",
    "mlogit",
    "ologit",
    "formula_display",
    "prediction",
    "mlj",
    "issues",
    "docs"
    ]
    include("$file.jl")
end
