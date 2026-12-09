@testset "Issues" begin
    @testset "Adjusted R-squared" begin
        x = collect(1.0:8.0)
        y = [2.0, 3.5, 5.0, 4.0, 7.0, 6.0, 9.0, 8.5]
        w = [1, 2, 1, 3, 1, 2, 1, 2]
        data = (; x, y, w)
        for weighted in (false, true)
            model = fit(EconometricModel, @formula(y ~ x), data; wts = weighted ? :w : nothing)
            rows = weighted ? [i for i in eachindex(x) for _ in 1:w[i]] : collect(eachindex(x))
            X = hcat(ones(length(rows)), x[rows])
            residual = y[rows] - X * (X \ y[rows])
            total = sum(abs2, y[rows] .- sum(y[rows]) / length(rows))
            expected = 1 - (sum(abs2, residual) / (length(rows) - 2)) /
                (total / (length(rows) - 1))
            @test adjr2(model) ≈ expected
        end
        for formula in (@formula(y ~ 0 + x), @formula(y ~ -1 + x))
            model = fit(EconometricModel, formula, data)
            @test !hasintercept(model)
            @test isnan(adjr2(model))
        end
    end

    @testset "Rank-deficient instruments" begin
        data = dataset("Ecdat", "Crime")
        data.duplicate = copy(data.PrbConv)
        data.w = Float64.(mod.(1:size(data, 1), 3) .+ 1)
        reference = @formula(CRMRTE ~ PrbConv + (AvgSen ~ PrbPris))
        redundant = @formula(CRMRTE ~ PrbConv + (AvgSen ~ PrbConv + duplicate + PrbPris))
        insufficient = @formula(CRMRTE ~ PrbConv + (AvgSen ~ PrbConv + duplicate))
        underidentified = @formula(CRMRTE ~ 1 + (AvgSen + PrbConv ~ PrbPris))
        for estimator in (EconometricModel, BetweenEstimator)
            options = estimator == BetweenEstimator ? (; panel = :County, wts = :w) : (; wts = :w)
            expected = fit(estimator, reference, data; options...)
            model = fit(estimator, redundant, data; options...)
            @test coef(model) ≈ coef(expected)
            @test predict(model) ≈ predict(expected)
            @test isnan(adjr2(model))
            @test_throws ArgumentError fit(estimator, insufficient, data; options...)
            @test_throws ArgumentError fit(estimator, underidentified, data; options...)

            if estimator == BetweenEstimator
                unfitted = fit(estimator, redundant, data; options..., fit = false)
                result = Econometrics.fit(
                    unfitted.estimator, unfitted.X, unfitted.y,
                    unfitted.z, unfitted.Z, unfitted.wts,
                )
                @test result[3] ≈ coef(expected)
                unfitted = fit(estimator, insufficient, data; options..., fit = false)
                @test_throws ArgumentError Econometrics.fit(
                    unfitted.estimator, unfitted.X, unfitted.y,
                    unfitted.z, unfitted.Z, unfitted.wts,
                )
            end
        end
    end

    @testset "Fixed-effects convergence" begin
        values = [1.0, 4.0, 2.0, 8.0, 3.0]
        groups = [[[1, 2], [3, 4, 5]], [[1, 3], [2, 4, 5]]]
        w = [1.0, 2.0, 1.0, 3.0, 2.0]
        indicators = hcat(ones(5), [1, 1, 0, 0, 0], [1, 0, 1, 0, 0])
        effects = indicators * ((indicators .* sqrt.(w)) \ (values .* sqrt.(w)))
        expected = values - effects .+ sum(values .* w) / sum(w)
        @test Econometrics.within(values, groups, w) ≈ expected atol = 1e-7
        @test Econometrics.within(hcat(values, 2 .* values), groups, w) ≈
            hcat(expected, 2 .* expected) atol = 1e-7
        @test_throws ConvergenceException Econometrics.within(values, groups, w; maxiter = 1)
        @test_throws ArgumentError Econometrics.within(values, groups, w; maxiter = 0)
        @test_throws ArgumentError Econometrics.within(values, groups, w; tol = 0)
    end

    @testset "Nonpositive Weights" begin
        x = randn(100)
        y = 2*x + randn(100)
        w = randn(100)
        data = DataFrame(x = x, y = y, w = w)
        # Test that no error is thrown
        # https://github.com/JuliaLang/julia/issues/18780#issuecomment-251534863
        @test fit(EconometricModel, @formula(y ~ x), data; wts = :w) isa Any
    end
end
