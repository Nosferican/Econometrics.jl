@testset "New-data prediction" begin
    data = dataset("Ecdat", "Crime")
    predictors = select(data, [:PrbConv, :AvgSen, :PrbPris])

    @testset "Linear and panel structural predictions" begin
        for iv in (false, true)
            formula = iv ? @formula(CRMRTE ~ PrbConv + (AvgSen ~ PrbPris)) :
                @formula(CRMRTE ~ PrbConv + AvgSen + PrbPris)
            absorbed = iv ?
                @formula(CRMRTE ~ PrbConv + (AvgSen ~ PrbPris) + absorb(County + Year)) :
                @formula(CRMRTE ~ PrbConv + AvgSen + PrbPris + absorb(County + Year))
            models = [
                fit(EconometricModel, formula, data),
                fit(BetweenEstimator, formula, data, panel = :County),
                fit(RandomEffectsEstimator, formula, data, panel = :County, time = :Year),
                fit(EconometricModel, absorbed, data),
            ]
            X = iv ? hcat(ones(size(data, 1)), data.PrbConv, data.AvgSen) :
                hcat(ones(size(data, 1)), data.PrbConv, data.AvgSen, data.PrbPris)
            newdata = iv ? select(predictors, [:PrbConv, :AvgSen]) : predictors
            for model in models
                @test predict(model, newdata) ≈ X * coef(model)
                @test predict(model, newdata[[8, 2], :]) ≈ (X * coef(model))[[8, 2]]
                @test length(predict(model, newdata[1:0, :])) == 0
            end
            if iv
                @test_throws ArgumentError predict(first(models), select(predictors, [:PrbConv, :PrbPris]))
            else
                @test predict(first(models), newdata) ≈ predict(first(models))
            end
        end
    end

    @testset "Fitted schema and retained columns" begin
        model = fit(EconometricModel, @formula(CRMRTE ~ log(PrbConv) * PrbPris), data)
        @test predict(model, predictors[[3, 1], :]) ≈ predict(model)[[3, 1]]
        @test predict(model, (; PrbConv = data.PrbConv, PrbPris = data.PrbPris)) ≈ predict(model)

        data.AvgSen2 = 2 .* data.AvgSen
        model = fit(EconometricModel, @formula(CRMRTE ~ PrbConv + AvgSen + AvgSen2), data)
        @test predict(model, select(data, [:PrbConv, :AvgSen, :AvgSen2])) ≈ predict(model)
        fit!(model)
        @test predict(model, select(data, [:PrbConv, :AvgSen, :AvgSen2])) ≈ predict(model)

        model = fit(EconometricModel, @formula(CRMRTE ~ 0 + PrbConv), data)
        @test predict(model, (; PrbConv = [0.2, 0.4])) ≈ [0.2, 0.4] .* only(coef(model))
        model = fit(EconometricModel, @formula(CRMRTE ~ 1), data)
        @test predict(model, (; row = [1, 2])) ≈ fill(only(coef(model)), 2)

        model = fit(EconometricModel, @formula(CRMRTE ~ PrbConv), data, fit = false)
        @test_throws ArgumentError predict(model, predictors)
        fit!(model)
        @test_throws ArgumentError predict(model, (; PrbConv = [missing]))
    end

    @testset "Multiple endogenous regressors" begin
        data_iv = CSV.read(joinpath(pkgdir(Econometrics), "data", "_72.csv"), DataFrame)
        model = fit(
            EconometricModel,
            @formula(V ~ 1 + (d + p ~ (c1 + c2 + r2 + p̃) * j)),
            data_iv,
        )
        newdata = select(data_iv, [:d, :p])
        @test predict(model, newdata) ≈ hcat(ones(size(data_iv, 1)), data_iv.d, data_iv.p) * coef(model)
    end

    @testset "Categorical probabilities" begin
        data_nominal = CSV.read(
            joinpath(pkgdir(Econometrics), "data", "insure.csv"),
            DataFrame,
            select = [:insure, :age, :male, :nonwhite, :site],
        ) |> dropmissing
        transform!(data_nominal, [:insure, :site] .=> categorical, renamecols = false)
        nominal = fit(
            EconometricModel, @formula(insure ~ age + male + nonwhite + site), data_nominal,
            contrasts = Dict(:insure => DummyCoding(base = "Uninsure"), :site => DummyCoding(base = 3)),
        )
        newdata = select(data_nominal, [:age, :male, :nonwhite, :site])
        @test predict(nominal, newdata) ≈ predict(nominal)
        subset = newdata[[9, 3], :]
        levels!(subset.site, reverse(levels(subset.site)))
        @test predict(nominal, subset) ≈ predict(nominal)[[9, 3], :]
        @test vec(sum(predict(nominal, subset), dims = 2)) ≈ ones(2)
        @test size(predict(nominal, newdata[1:0, :])) == (0, 3)
        unseen = copy(newdata[1:1, :])
        unseen.site = categorical([99])
        @test_throws KeyError predict(nominal, unseen)

        data_ordinal = dataset("Ecdat", "Kakadu")
        data_ordinal.RecParks = categorical(Int.(data_ordinal.RecParks), ordered = true)
        ordinal = fit(EconometricModel, @formula(RecParks ~ Age + Sex + Schooling), data_ordinal)
        newdata = select(data_ordinal, [:Age, :Sex, :Schooling])
        probabilities = predict(ordinal, newdata)
        @test probabilities ≈ predict(ordinal)
        @test predict(ordinal, newdata[[9, 3], :]) ≈ probabilities[[9, 3], :]
        @test all(>=(0), probabilities)
        @test vec(sum(probabilities, dims = 2)) ≈ ones(size(newdata, 1))
        @test size(predict(ordinal, newdata[1:0, :])) == (0, 5)
        extreme = (; Age = [-1e6, 1e6], Sex = fill(first(data_ordinal.Sex), 2), Schooling = [0, 0])
        probabilities = predict(ordinal, extreme)
        @test all(isfinite, probabilities)
        @test vec(sum(probabilities, dims = 2)) ≈ ones(2)
    end
end
