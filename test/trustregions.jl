using Test
using Ariadne
using LinearAlgebra

# Generalized Rosenbrock, see `linesearches.jl`
function generalized_rosenbrock(x, _)
    return vcat(
        1 - x[1],
        10 .* (x[2:end] .- x[1:(end - 1)] .* x[1:(end - 1)])
    )
end

@testset "DoglegTrustRegion" begin
    @testset "Generalized Rosenbrock" begin
        # The Newton method without globalization fails for N >= 9
        for N in (2, 4, 9, 10, 12), forcing in (Ariadne.EisenstatWalker(), Ariadne.Fixed(0.1), nothing)
            x_start = vcat(-1.2, ones(N - 1))
            x, result = newton_krylov(
                generalized_rosenbrock, x_start;
                trustregion = DoglegTrustRegion(), forcing, max_niter = 10_000,
            )
            @test result.solved
            @test result.status === :converged
            @test x ≈ ones(N) rtol = 1.0e-2
        end
    end

    @testset "Rejected steps" begin
        # The full Newton step for atan(x) = 0 from x = 3 overshoots to |x| > 3, where
        # |atan(x)| is larger
        A!(res, x, _) = (res[1] = atan(x[1]); nothing)
        _, result = newton_krylov!(A!, [3.0]; max_niter = 20)
        @test !result.solved

        norms = Float64[]
        x, result = newton_krylov!(
            A!, [3.0]; trustregion = DoglegTrustRegion(),
            callback = (u, res, norm_res) -> push!(norms, norm_res),
        )
        @test result.solved
        @test abs(x[1]) < 1.0e-6
        @test result.stats.rejected_steps > 0
        @test result.stats.linesearch_failures == 0
        # The callback is called once for the initial guess and once per Newton iteration
        @test length(norms) == result.stats.outer_iterations + 1
        # Monotone decrease of the residual norm, which does not change in rejected steps
        @test issorted(norms; rev = true)
        @test count(iszero, diff(norms)) == result.stats.rejected_steps

        # A rejected step restores the state and the residual, and does not solve again
        ws = NewtonKrylovWorkspace(A!, [3.0], nothing, zeros(1))
        _, result = newton_krylov!(ws; trustregion = DoglegTrustRegion(), max_niter = 1)
        @test result.status === :max_iterations
        @test result.stats.rejected_steps == 1
        @test ws.u == [3.0]
        @test ws.res == [atan(3.0)]
        _, result2 = newton_krylov!(ws; trustregion = DoglegTrustRegion(), max_niter = 2)
        @test result2.stats.rejected_steps >= 1
        @test result2.stats.inner_iterations == result.stats.inner_iterations

        # With a small initial radius, the first steps are steepest-descent steps
        x, result = newton_krylov!(A!, [3.0]; trustregion = DoglegTrustRegion(; Δ₀ = 0.1))
        @test result.solved
        @test result.stats.rejected_steps == 0

        # The radius is bounded by Δ_max
        steps = Float64[]
        prior = Ref(3.0)
        x, result = newton_krylov!(
            A!, [3.0]; trustregion = DoglegTrustRegion(; Δ_max = 0.5),
            callback = (u, res, norm_res) -> (push!(steps, abs(u[1] - prior[])); prior[] = u[1]),
        )
        @test result.solved
        @test maximum(steps) <= 0.5 * (1 + 1.0e-12)
    end

    @testset "Exceptions in trial states" begin
        # The full Newton step from x = 3 for log(x) = 0 is x = 3 - 3 log(3) < 0,
        # where `log` throws a `DomainError`
        L!(res, x, _) = (res[1] = log(x[1]); nothing)
        x, result = newton_krylov!(L!, [3.0]; trustregion = DoglegTrustRegion())
        @test result.solved
        @test x[1] ≈ 1
        @test result.stats.rejected_steps > 0
        @test_throws DomainError newton_krylov!(
            L!, [3.0]; trustregion = DoglegTrustRegion(; reject_exceptions = ())
        )
        @test_logs (:info, r"Trust region: the residual of the trial state threw an exception") match_mode = :any newton_krylov!(
            L!, [3.0]; trustregion = DoglegTrustRegion(), verbose = 1
        )
    end

    @testset "Stagnation" begin
        # x^2 + 1 = 0 has no real solution; the merit function has a minimum at x = 0
        Q!(res, x, _) = (res[1] = x[1]^2 + 1; nothing)
        x, result = newton_krylov!(Q!, [1.0]; trustregion = DoglegTrustRegion(), max_niter = 500)
        @test !result.solved
        @test result.status in (:trustregion_failed, :max_iterations, :krylov_failed)
        @test isfinite(result.stats.norm_res)
        @test result.stats.norm_res <= 2.0
    end

    @testset "Float32" begin
        x, result = newton_krylov(
            generalized_rosenbrock, vcat(-1.2f0, ones(Float32, 9));
            trustregion = DoglegTrustRegion(), tol_rel = 1.0f-4, tol_abs = 1.0f-5, max_niter = 10_000,
        )
        @test result.solved
        @test eltype(x) == Float32
        @test result.stats.norm_res isa Float32
    end
end

@testset "SteihaugTrustRegion" begin
    # Extended Rosenbrock function, a nonconvex objective: the Hessian is indefinite
    # in parts of the domain, e.g., at the standard starting point
    function rosenbrock(x, _)
        f = zero(eltype(x))
        for i in 1:2:length(x)
            f += 100 * (x[i + 1] - x[i]^2)^2 + (1 - x[i])^2
        end
        return f
    end
    function rosenbrock_grad!(g, x, _)
        for i in 1:2:length(x)
            g[i] = -400 * x[i] * (x[i + 1] - x[i]^2) - 2 * (1 - x[i])
            g[i + 1] = 200 * (x[i + 1] - x[i]^2)
        end
        return nothing
    end
    x_start(N) = repeat([-1.2, 1.0], N ÷ 2)

    @testset "Rosenbrock, algo = $algo" for algo in (:cg, :cr)
        for N in (2, 10, 50), forcing in (Ariadne.EisenstatWalker(), Ariadne.Fixed(0.1))
            objectives = Float64[]
            x, result = newton_krylov!(
                rosenbrock_grad!, x_start(N);
                algo, trustregion = SteihaugTrustRegion(rosenbrock), forcing, max_niter = 1_000,
                tol_rel = 0.0, tol_abs = 1.0e-8,
                callback = (u, res, norm_res) -> push!(objectives, rosenbrock(u, nothing)),
            )
            @test result.solved
            @test x ≈ ones(N) atol = 1.0e-6
            # Accepted steps decrease the objective, rejected steps do not change it
            @test issorted(objectives; rev = true)
            @test count(iszero, diff(objectives)) >= result.stats.rejected_steps
        end
    end

    @testset "Newton-CG without globalization fails" begin
        # Conjugate gradients on the indefinite Hessian at the starting point
        _, result = newton_krylov!(
            rosenbrock_grad!, x_start(10);
            algo = :cg, forcing = Ariadne.Fixed(0.1), max_niter = 100, on_krylov_failure = :continue,
        )
        @test !result.solved
    end

    @testset "Convex quadratic" begin
        # f(x) = ½ xᵀAx - bᵀx: a large initial radius gives the Newton step
        A = [4.0 1.0 0.0; 1.0 3.0 1.0; 0.0 1.0 2.0]
        b = [1.0, 2.0, 3.0]
        quad(x, _) = dot(x, A, x) / 2 - dot(b, x)
        quad_grad!(g, x, _) = (mul!(g, A, x); g .-= b; nothing)
        x, result = newton_krylov!(
            quad_grad!, zeros(3);
            algo = :cg, trustregion = SteihaugTrustRegion(quad; Δ₀ = 100.0), forcing = Ariadne.Fixed(1.0e-10),
        )
        @test result.solved
        @test x ≈ A \ b
        @test result.stats.outer_iterations == 1
        @test result.stats.rejected_steps == 0

        # With a small radius, the steps are on the boundary until the radius has grown
        steps = Float64[]
        prior = zeros(3)
        x, result = newton_krylov!(
            quad_grad!, zeros(3);
            algo = :cg, trustregion = SteihaugTrustRegion(quad; Δ₀ = 0.01), forcing = Ariadne.Fixed(1.0e-10),
            callback = (u, res, norm_res) -> (push!(steps, norm(u - prior)); prior .= u),
        )
        @test result.solved
        @test x ≈ A \ b
        @test steps[2] ≈ 0.01
        @test steps[3] ≈ 0.02
        @test result.stats.outer_iterations > 2

        # Preconditioned: the radius is measured in the norm of the preconditioner
        x, result = newton_krylov!(
            quad_grad!, zeros(3);
            algo = :cg, trustregion = SteihaugTrustRegion(quad; Δ₀ = 0.01), forcing = Ariadne.Fixed(1.0e-10),
            M = J -> Diagonal(1 ./ diag(A)),
        )
        @test result.solved
        @test x ≈ A \ b
    end

    @testset "Arguments" begin
        # The Krylov solver needs to support a trust-region radius
        @test_throws ArgumentError newton_krylov!(
            rosenbrock_grad!, x_start(2); algo = :gmres, trustregion = SteihaugTrustRegion(rosenbrock)
        )
        # A trust region replaces the line search
        @test_throws ArgumentError newton_krylov!(
            rosenbrock_grad!, x_start(2);
            algo = :cg, trustregion = SteihaugTrustRegion(rosenbrock), linesearch! = BacktrackingLineSearch(),
        )
        @test_throws ArgumentError DoglegTrustRegion(; Δ₀ = -1.0)
        @test_throws ArgumentError DoglegTrustRegion(; shrink = 1.5)
        @test_throws ArgumentError DoglegTrustRegion(; expand = 0.5)
        @test_throws ArgumentError DoglegTrustRegion(; accept = 0.5, shrink_below = 0.25)
        @test_throws ArgumentError SteihaugTrustRegion(rosenbrock; Δ_max = 0.0)
    end
end

@testset "Trust-region radius update" begin
    tr = DoglegTrustRegion(; Δ_max = 3.0)
    update_radius = Ariadne.update_radius
    # Poor agreement: shrink relative to the length of the step
    @test update_radius(tr, 1.0, 0.1, 1.0, true) == 0.25
    @test update_radius(tr, 1.0, 0.1, 0.4, false) == 0.1
    @test update_radius(tr, 1.0, NaN, 1.0, true) == 0.25
    @test update_radius(tr, 1.0, -Inf, 1.0, true) == 0.25
    # Good agreement: keep
    @test update_radius(tr, 1.0, 0.5, 1.0, true) == 1.0
    # Very good agreement: expand only if the step is on the boundary, up to Δ_max
    @test update_radius(tr, 1.0, 0.9, 1.0, true) == 2.0
    @test update_radius(tr, 1.0, 0.9, 0.5, false) == 1.0
    @test update_radius(tr, 2.0, 0.9, 2.0, true) == 3.0
    @test update_radius(tr, 1.0f0, 0.9f0, 1.0f0, true) isa Float32
end
