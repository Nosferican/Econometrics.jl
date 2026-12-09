module TestDatasets

using CSV, DataFrames
import RDatasets

dataset(package::AbstractString, name::AbstractString) = RDatasets.dataset(package, name)
wagepan() = CSV.read(joinpath(@__DIR__, "..", "data", "wagepan.csv"), DataFrame)

end
