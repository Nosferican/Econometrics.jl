using Documenter, Econometrics, StatsAPI

include("doctest_setup.jl")

makedocs(
    root = @__DIR__,
    sitename = "Econometrics",
    format = Documenter.HTML(assets = [joinpath("assets", "custom.css")]),
    modules = [Econometrics, StatsAPI],
    pages = [
        "Introduction" => "index.md",
        "Getting Started" => "getting_started.md",
        "Estimators" => "estimators.md",
        "API" => "api.md",
    ],
    checkdocs = :none,
)

deploydocs(
    repo = "github.com/Nosferican/Econometrics.jl.git",
    push_preview = true
    )
