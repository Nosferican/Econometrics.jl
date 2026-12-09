using Documenter

include(joinpath(@__DIR__, "..", "docs", "doctest_setup.jl"))
doctest(Econometrics)
