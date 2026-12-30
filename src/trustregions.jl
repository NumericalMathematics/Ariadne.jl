##
# Trust regions
##

"""
    AbstractTrustRegion

Trust-region globalization of [`newton_krylov!`](@ref), selected with the keyword argument
`trustregion`. In each Newton iteration, a trial step `d` with `‖d‖ <= Δ` is computed and
the ratio

    ρ = (merit(u) - merit(u + d)) / (predicted reduction of the model)

decides whether the step is accepted (`ρ > accept`) and how the radius `Δ` changes: it is
multiplied by `shrink` if `ρ < shrink_below`, and by `expand` (up to `Δ_max`) if
`ρ > expand_above` and the step is on the boundary of the trust region. A rejected step
leaves `u` unchanged and counts as a Newton iteration (see `stats.rejected_steps` of
[`Ariadne.Stats`](@ref)).

## Implemented variants
- [`SteihaugTrustRegion`](@ref): for the minimization of an objective `f` with `F = ∇f`,
  with the truncated conjugate gradient method.
- [`DoglegTrustRegion`](@ref): for general nonlinear systems, with any Krylov solver.

Trial states whose residual evaluation throws an exception of one of the types
`reject_exceptions` are rejected, as in [`BacktrackingLineSearch`](@ref).
"""
abstract type AbstractTrustRegion end

"""
    SteihaugTrustRegion(objective; Δ₀ = nothing, Δ_max = Inf, accept = 1.0e-4,
                        shrink_below = 0.25, expand_above = 0.75, shrink = 0.25,
                        expand = 2.0, reject_exceptions = (DomainError,))

Trust-region Newton method for the minimization of `objective(u, p)`, where the residual
of [`newton_krylov!`](@ref) is its gradient, `F(u) = ∇f(u)`, and the Jacobian is its
(symmetric) Hessian.

The trust-region subproblem

    min_d  q(d) = F(u)ᵀd + ½ dᵀ J(u) d    subject to    ‖d‖ <= Δ

is solved approximately by the Krylov solver, which must support the keyword argument
`radius`: `algo = :cg` (Steihaug-Toint truncated conjugate gradient [Steihaug1983](@cite))
or `algo = :cr`. The solver stops when it reaches the tolerance of the forcing term, the
boundary of the trust region, or a direction of nonpositive curvature (along which it
steps to the boundary), so the Hessian does not need to be positive definite. The step is
accepted based on the actual reduction of the objective, `f(u) - f(u + d)`, relative to
the predicted reduction `-q(d)`, which costs one additional Jacobian-vector product per
iteration.

The initial radius `Δ₀` defaults to `‖F(u₀)‖`. With a preconditioner `M`, Krylov.jl
measures the radius in the norm induced by the preconditioner.
"""
struct SteihaugTrustRegion{F} <: AbstractTrustRegion
    objective::F
    Δ₀::Union{Nothing, Float64}
    Δ_max::Float64
    accept::Float64
    shrink_below::Float64
    expand_above::Float64
    shrink::Float64
    expand::Float64
    reject_exceptions::Tuple
end

"""
    DoglegTrustRegion(; Δ₀ = nothing, Δ_max = Inf, accept = 1.0e-4,
                      shrink_below = 0.25, expand_above = 0.75, shrink = 0.25,
                      expand = 2.0, reject_exceptions = (DomainError,))

Dogleg trust-region method [Powell1970](@cite) for general nonlinear systems `F(u) = 0`
with the merit function `½ ‖F(u)‖²` and the model `m(d) = ½ ‖F(u) + J(u) d‖²`.

The (inexact) Newton step `d_N` is computed by any Krylov solver, e.g., the default
`algo = :gmres`, with the tolerance of the forcing term, as without a trust region
[Pawlowski2008](@cite). The trial step is

- `d_N`, if `‖d_N‖ <= Δ`,
- the steepest-descent step to the boundary, if the Cauchy point `d_C`, the minimizer of
  the model along the steepest-descent direction `-JᵀF`, is outside of the trust region,
- the point on the segment from `d_C` to `d_N` on the boundary, otherwise.

If the model predicts a smaller reduction for this step than for the Cauchy step, which
can happen for an inexact Newton step, the Cauchy step (truncated to the trust region) is
taken instead.

Each accepted step costs one adjoint product `JᵀF` (reverse-mode AD) and two
Jacobian-vector products in addition to the Krylov solve. After a rejected step, the
trial step for the smaller radius is recomputed without any products or Krylov
iterations.

The initial radius `Δ₀` defaults to the length of the first Newton step, so that the
first trial step is the Newton step.
"""
struct DoglegTrustRegion <: AbstractTrustRegion
    Δ₀::Union{Nothing, Float64}
    Δ_max::Float64
    accept::Float64
    shrink_below::Float64
    expand_above::Float64
    shrink::Float64
    expand::Float64
    reject_exceptions::Tuple
end

function check_trustregion_parameters(Δ₀, Δ_max, accept, shrink_below, expand_above, shrink, expand)
    (Δ₀ === nothing || Δ₀ > 0) || throw(ArgumentError("Δ₀ must be positive"))
    Δ_max > 0 || throw(ArgumentError("Δ_max must be positive"))
    0 <= accept < shrink_below <= expand_above ||
        throw(ArgumentError("the thresholds must satisfy 0 <= accept < shrink_below <= expand_above"))
    0 < shrink < 1 || throw(ArgumentError("shrink must be in (0, 1)"))
    expand >= 1 || throw(ArgumentError("expand must be at least 1"))
    return nothing
end

function SteihaugTrustRegion(
        objective; Δ₀ = nothing, Δ_max = Inf, accept = 1.0e-4, shrink_below = 0.25,
        expand_above = 0.75, shrink = 0.25, expand = 2.0, reject_exceptions = (DomainError,)
    )
    check_trustregion_parameters(Δ₀, Δ_max, accept, shrink_below, expand_above, shrink, expand)
    return SteihaugTrustRegion(
        objective, Δ₀, Δ_max, accept, shrink_below, expand_above, shrink, expand, reject_exceptions
    )
end

function DoglegTrustRegion(;
        Δ₀ = nothing, Δ_max = Inf, accept = 1.0e-4, shrink_below = 0.25,
        expand_above = 0.75, shrink = 0.25, expand = 2.0, reject_exceptions = (DomainError,)
    )
    check_trustregion_parameters(Δ₀, Δ_max, accept, shrink_below, expand_above, shrink, expand)
    return DoglegTrustRegion(
        Δ₀, Δ_max, accept, shrink_below, expand_above, shrink, expand, reject_exceptions
    )
end

# The radius after a trial step with ratio `ρ`. `step_norm` is the length of the trial step
# in the norm of the trust region, and `on_boundary` whether it is on its boundary.
function update_radius(tr::AbstractTrustRegion, Δ, ρ, step_norm, on_boundary::Bool)
    if !(ρ >= tr.shrink_below) # also if ρ is NaN
        return oftype(Δ, tr.shrink * min(Δ, step_norm))
    elseif ρ > tr.expand_above && on_boundary
        return oftype(Δ, min(tr.expand * Δ, tr.Δ_max))
    end
    return Δ
end

##
# Steihaug
##

mutable struct SteihaugState{T, A}
    Δ::T
    merit::T
    const Jd::A
    const u_prior::A
end

function init_trustregion(tr::SteihaugTrustRegion, ws, norm_res, preconditioned::Bool)
    if !(ws.krylov isa Union{Krylov.CgWorkspace, Krylov.CrWorkspace})
        throw(ArgumentError("SteihaugTrustRegion requires a Krylov solver with a trust-region radius, `algo = :cg` or `algo = :cr`"))
    end
    T = typeof(norm_res)
    Δ = tr.Δ₀ === nothing ? norm_res : convert(T, tr.Δ₀)
    Δ = min(Δ, convert(T, tr.Δ_max))
    merit = convert(T, tr.objective(ws.u, ws.p))
    return SteihaugState(Δ, merit, similar(ws.res), similar(ws.u))
end

# A new Krylov solve is needed for every trial step, also after a rejected step, since the
# iterates of the truncated conjugate gradient method depend on the radius.
needs_solve(::SteihaugState, fresh::Bool) = true
trustregion_krylov_kwargs(state::SteihaugState) = (; radius = state.Δ)

function trial_step!(state::SteihaugState, tr::SteihaugTrustRegion, ws, fresh::Bool, preconditioned::Bool)
    d = ws.krylov.x
    # Predicted reduction -q(d) = -F(u)ᵀd - ½ dᵀJd, with -F(u) in `ws.neg_res`
    mul!(state.Jd, ws.J, d)
    predicted = real(dot(ws.neg_res, d)) - real(dot(d, state.Jd)) / 2
    if preconditioned
        # The radius is measured in the norm of the preconditioner, which is not
        # available here: do not use the length of the step to shrink the radius, and
        # allow the radius to grow after every very successful step.
        return d, predicted, state.Δ, true
    end
    step_norm = norm(d)
    return d, predicted, step_norm, step_norm >= (1 - sqrt(eps(typeof(step_norm)))) * state.Δ
end

trial_merit(::SteihaugState, tr::SteihaugTrustRegion, ws, norm_res) = tr.objective(ws.u, ws.p)

##
# Dogleg
##

mutable struct DoglegState{T, A, B}
    Δ::T
    merit::T
    const g::A   # JᵀF, the gradient of the merit function
    const d::A   # trial step
    const Jg::B  # J g
    const JdN::B # J d_N
    const u_prior::A
    # Scalars of the current iterate
    norm_g::T
    norm_dN::T
    g_dN::T      # gᵀ d_N
    α::T         # the Cauchy point is -α g
    F_Jg::T      # Fᵀ J g
    F_JdN::T     # Fᵀ J d_N
    Jg_Jg::T
    Jg_JdN::T
    JdN_JdN::T
end

function init_trustregion(tr::DoglegTrustRegion, ws, norm_res, preconditioned::Bool)
    T = typeof(norm_res)
    # `Δ = 0` marks a radius that is set from the first Newton step
    Δ = tr.Δ₀ === nothing ? zero(T) : min(convert(T, tr.Δ₀), convert(T, tr.Δ_max))
    z = zero(T)
    return DoglegState(
        Δ, norm_res^2 / 2, similar(ws.u), similar(ws.u), similar(ws.res), similar(ws.res),
        similar(ws.u), z, z, z, z, z, z, z, z, z
    )
end

# After a rejected step, the Newton step and the Cauchy point are unchanged.
needs_solve(::DoglegState, fresh::Bool) = fresh
trustregion_krylov_kwargs(::DoglegState) = (;)

# Predicted reduction ½‖F‖² - ½‖F + J d‖² of the step d = a g + b d_N
function dogleg_predicted(state::DoglegState, a, b)
    F_Jd = a * state.F_Jg + b * state.F_JdN
    Jd_Jd = a^2 * state.Jg_Jg + 2 * a * b * state.Jg_JdN + b^2 * state.JdN_JdN
    return -F_Jd - Jd_Jd / 2
end

function trial_step!(state::DoglegState, tr::DoglegTrustRegion, ws, fresh::Bool, preconditioned::Bool)
    T = typeof(state.Δ)
    dN = ws.krylov.x
    (; g, d, Jg, JdN) = state
    if fresh
        # g = JᵀF, with -F(u) in `ws.neg_res`
        mul!(g, adjoint(ws.J), ws.neg_res)
        g .*= -1
        mul!(Jg, ws.J, g)
        mul!(JdN, ws.J, dN)
        state.norm_g = norm(g)
        state.norm_dN = norm(dN)
        state.g_dN = real(dot(g, dN))
        state.F_Jg = -real(dot(ws.neg_res, Jg))
        state.F_JdN = -real(dot(ws.neg_res, JdN))
        state.Jg_Jg = real(dot(Jg, Jg))
        state.Jg_JdN = real(dot(Jg, JdN))
        state.JdN_JdN = real(dot(JdN, JdN))
        # Minimizer of the model along -g
        state.α = state.Jg_Jg > 0 ? state.norm_g^2 / state.Jg_Jg : zero(T)
        if iszero(state.Δ)
            state.Δ = min(state.norm_dN, convert(T, tr.Δ_max))
        end
    end
    (; Δ, norm_g, norm_dN, α) = state

    # Cauchy step, truncated to the trust region: a_C g
    a_C = α * norm_g <= Δ ? -α : (norm_g > 0 ? -Δ / norm_g : zero(T))

    # Dogleg step a g + b d_N
    if norm_dN <= Δ
        a, b = zero(T), one(T)
    elseif α * norm_g >= Δ
        a, b = a_C, zero(T)
    else
        # ‖d_C + τ (d_N - d_C)‖ = Δ with d_C = -α g
        dC_dN = -α * state.g_dN
        dC_dC = (α * norm_g)^2
        qa = norm_dN^2 - 2 * dC_dN + dC_dC
        qb = 2 * (dC_dN - dC_dC)
        qc = dC_dC - Δ^2
        τ = qa > 0 ? (-qb + sqrt(max(qb^2 - 4 * qa * qc, zero(T)))) / (2 * qa) : zero(T)
        τ = clamp(τ, zero(T), one(T))
        a, b = -(1 - τ) * α, τ
    end

    predicted = dogleg_predicted(state, a, b)
    predicted_C = dogleg_predicted(state, a_C, zero(T))
    if !(predicted >= predicted_C) # also if `predicted` is NaN
        a, b, predicted = a_C, zero(T), predicted_C
    end

    @. d = a * g + b * dN
    step_norm = norm(d)
    return d, predicted, step_norm, step_norm >= (1 - sqrt(eps(T))) * Δ
end

trial_merit(::DoglegState, ::DoglegTrustRegion, ws, norm_res) = norm_res^2 / 2

##
# Newton iteration
##

function newton_krylov_trustregion!(
        ws::NewtonKrylovWorkspace, tr::AbstractTrustRegion;
        tol_rel, tol_abs, max_niter, forcing, verbose, M, N, krylov_kwargs,
        on_krylov_failure, callback,
    )
    t₀ = time_ns()
    norm_res = evaluate!(ws)
    callback(ws.u, ws.res, norm_res)

    tol = tol_rel * norm_res + tol_abs
    η = forcing !== nothing ? initial(forcing) : missing

    verbose > 0 && @info "Jacobian-Free Newton-Krylov with trust region" res₀ = norm_res tol tol_rel tol_abs η

    stats = Stats(0, 0, norm_res)
    status = isfinite(norm_res) ? :max_iterations : :nonfinite
    preconditioned = M !== nothing || N !== nothing
    if isfinite(norm_res) && norm_res > tol
        state = init_trustregion(tr, ws, norm_res, preconditioned)
    end

    # Whether `u` changed since the last Krylov solve
    fresh = true
    preconditioner_kwargs = (;)
    while isfinite(norm_res) && norm_res > tol && stats.outer_iterations < max_niter
        inner_iterations = 0
        krylov_solved = true
        if needs_solve(state, fresh)
            if fresh
                # The preconditioners only depend on `u`
                preconditioner_kwargs = newton_preconditioner_kwargs(ws, M, N)
            end
            kwargs = (; preconditioner_kwargs..., krylov_solve_kwargs(krylov_kwargs)...)
            kwargs = newton_forcing_kwargs(ws, forcing, η, kwargs)
            kwargs = (; kwargs..., trustregion_krylov_kwargs(state)...)

            # Solve: J d = -res = -F(u), see `newton_krylov!`
            (; neg_res, res) = ws
            @. neg_res = -res
            krylov_solve!(ws.krylov, ws.J, neg_res; kwargs...)
            krylov_stats = ws.krylov.stats
            krylov_solved = krylov_stats.solved
            inner_iterations = krylov_stats.niter

            if !krylov_solved && on_krylov_failure === :stop
                # `ws.res` was overwritten by the Jacobian-vector products
                evaluate!(ws)
                stats = Stats(
                    stats.outer_iterations, stats.inner_iterations + inner_iterations,
                    norm_res, stats.krylov_failures + 1, stats.linesearch_failures,
                    stats.rejected_steps
                )
                status = :krylov_failed
                verbose > 0 && @info "Krylov solver failed" krylov_stats.status
                break
            end
        end

        d, predicted, step_norm, on_boundary = trial_step!(state, tr, ws, fresh, preconditioned)
        Δ = state.Δ

        # Trial state
        copyto!(state.u_prior, ws.u)
        ws.u .+= d
        norm_res_trial = LineSearches.evaluate_or_inf!(
            ws, tr.reject_exceptions; verbose, context = "Trust region"
        )
        if isfinite(norm_res_trial)
            merit_trial = oftype(state.merit, trial_merit(state, tr, ws, norm_res_trial))
            ρ = predicted > 0 ? (state.merit - merit_trial) / predicted : oftype(state.merit, -Inf)
        else
            merit_trial = oftype(state.merit, Inf)
            ρ = oftype(state.merit, -Inf)
        end
        accepted = ρ > tr.accept # false if ρ is NaN
        state.Δ = update_radius(tr, Δ, ρ, step_norm, on_boundary)

        if accepted
            norm_res_prior = norm_res
            norm_res = oftype(norm_res, norm_res_trial)
            state.merit = merit_trial
            fresh = true
            if forcing !== nothing
                η = forcing(η, tol, norm_res, norm_res_prior)
            end
        else
            # Restore the state and its residual
            copyto!(ws.u, state.u_prior)
            @. ws.res = -ws.neg_res
            fresh = false
        end
        callback(ws.u, ws.res, norm_res)

        stats = Stats(
            stats.outer_iterations + 1, stats.inner_iterations + inner_iterations,
            norm_res, stats.krylov_failures + !krylov_solved, stats.linesearch_failures,
            stats.rejected_steps + !accepted
        )
        verbose > 0 && @info "Newton" iter = stats.outer_iterations norm_res η ρ Δ accepted stats

        if !accepted && !(state.Δ > eps(typeof(Δ)) * max(norm(ws.u), one(Δ)))
            # No step of representable length reduces the merit function
            status = :trustregion_failed
            verbose > 0 && @info "Trust-region radius became too small" state.Δ
            break
        end
    end
    if isfinite(norm_res) && norm_res <= tol
        status = :converged
    elseif !isfinite(norm_res)
        status = :nonfinite
    end
    t = (time_ns() - t₀) / 1.0e9
    return ws.u, (; solved = status === :converged, status, stats, t)
end
