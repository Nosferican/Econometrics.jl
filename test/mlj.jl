using StatisticalMeasures: brier_loss

@testset "MLJ model interface" begin
    pdf = Econometrics.Distributions.pdf
    data = CSV.read(joinpath(pkgdir(Econometrics), "data", "insure.csv"), DataFrame, select = [:insure, :age, :male, :nonwhite, :site]) |>
        dropmissing |>
        (data -> transform!(data, [:insure, :site] .=> categorical, renamecols = false))
    @testset "Econometrics.jl + MLJModelInterface.jl" begin
        @testset "specify contrasts" begin
            contrasts = Dict(:insure => DummyCoding(base = "Uninsure"))
            formula = @formula(insure ~ age + male + nonwhite + site)
            label = :insure
            model = EconometricsMLJModel(;
                model = EconometricModel,
                contrasts = contrasts,
                formula = formula,
                label = label,
                )
            X = data[!, [:age, :male, :nonwhite, :site]]
            y = data[!, :insure]
            verbosity = 1
            fitresult, _, _ = MLJModelInterface.fit(model, verbosity, X, y)
            @test fitresult.model isa EconometricModel
            Xnew = deepcopy(X)
            ynew = MLJModelInterface.predict(model, fitresult, Xnew)
            @test hcat((pdf.(ynew, c) for c in fitresult.model.estimator.categories)...) ≈
                predict(fitresult.model)
        end
        @testset "w/o specifying contrasts" begin
            formula = @formula(insure ~ age + male + nonwhite + site)
            label = :insure
            model = EconometricsMLJModel(;
                model = EconometricModel,
                formula = formula,
                label = label,
                )
            X = data[!, [:age, :male, :nonwhite, :site]]
            y = data[!, :insure]
            verbosity = 1
            fitresult, _, _ = MLJModelInterface.fit(model, verbosity, X, y)
            @test fitresult.model isa EconometricModel
            Xnew = deepcopy(X)
            ynew = MLJModelInterface.predict(model, fitresult, Xnew)
            @test hcat((pdf.(ynew, c) for c in fitresult.model.estimator.categories)...) ≈
                predict(fitresult.model)
        end
    end
    @testset "Econometrics.jl + MLJBase.jl" begin
        contrasts = Dict(:insure => DummyCoding(base = "Uninsure"))
        formula = @formula(insure ~ age + male + nonwhite + site)
        label = :insure
        model = EconometricsMLJModel(;
            model = EconometricModel,
            contrasts = contrasts,
            formula = formula,
            label = label,
            )
        X = data[!, [:age, :male, :nonwhite, :site]]
        y = data[!, :insure]
        mach = MLJBase.machine(model, X, y)
        MLJBase.fit!(mach)
        @test mach.fitresult.model isa EconometricModel
        Xnew = deepcopy(X)
        ynew = MLJBase.predict(mach, Xnew)
        @test hcat((pdf.(ynew, c) for c in mach.fitresult.model.estimator.categories)...) ≈
            predict(mach.fitresult.model)
        @test length(MLJBase.predict(mach, Xnew[1:0, :])) == 0
        mach = MLJBase.machine(model, X, y)
        cv_result = MLJBase.evaluate!(
            mach,
            resampling = MLJBase.CV(nfolds = 6, rng = 42),
            measures = brier_loss,
            operation = MLJBase.predict,
            verbosity = 0,
        )
        @test all(isfinite, cv_result.measurement)
    end
    @testset "Ordinal target pool" begin
        X = (; x = repeat([-1.0, 0.0, 1.0], inner = 12))
        y = categorical(repeat([1, 1, 1, 2, 2, 3], 6), ordered = true)
        levels!(y, [1, 2, 3, 4])
        model = EconometricsMLJModel(
            model = EconometricModel, formula = @formula(y ~ x), label = :y,
        )
        mach = MLJBase.machine(model, X, y)
        MLJBase.fit!(mach, verbosity = 0)
        ynew = MLJBase.predict(mach, (; x = [0.5, -0.5]))
        @test MLJBase.classes(first(ynew)) == MLJBase.classes(first(y))
        @test all(iszero, pdf.(ynew, 4))
        @test hcat((pdf.(ynew, c) for c in 1:3)...) ≈
            predict(mach.fitresult.model, (; x = [0.5, -0.5]))
    end
    @testset "Deterministic linear and IV adapters" begin
        data_linear = dataset("Ecdat", "Crime")
        for formula in (
            @formula(CRMRTE ~ PrbConv + AvgSen),
            @formula(CRMRTE ~ PrbConv + (AvgSen ~ PrbPris)),
        )
            X = select(data_linear, [:PrbConv, :AvgSen, :PrbPris])
            model = EconometricsMLJRegressor(formula = formula, label = :CRMRTE)
            mach = MLJBase.machine(model, X, data_linear.CRMRTE)
            MLJBase.fit!(mach, verbosity = 0)
            Xnew = select(X[[7, 2], :], [:PrbConv, :AvgSen])
            @test MLJBase.predict(mach, Xnew) ≈
                hcat(ones(2), Xnew.PrbConv, Xnew.AvgSen) * coef(mach.fitresult)
            weights = fill(2, size(X, 1))
            weighted, _, _ = MLJModelInterface.fit(model, 0, X, data_linear.CRMRTE, weights)
            @test predict(weighted, Xnew) ≈ MLJBase.predict(mach, Xnew)
            @test sum(Econometrics.weights(weighted)) == sum(weights)
        end
    end
end
