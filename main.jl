using Graphs
using SparseArrays
using PyCall
using LinearAlgebra
using Distributions
using Printf
using DataStructures
using Random
using Laplacians


function is_symmetric(A::AbstractMatrix)
    return A == A'
end

mutable struct MyGraph
    n::Int
    m::Int
    D_vec::Vector{Int}  
    A::SparseMatrixCSC{Int, Int}  
    edge::Set{Tuple{Int, Int}}
end

function read_graph(n::Int, filename::String)
    t1 = time()
    g = SimpleGraph(n)  
    seen = Set{Tuple{Int, Int}}()
    open(filename, "r") do f
        for (line_num, line) in enumerate(eachline(f))
            line = strip(line)
            if isempty(line) || startswith(line, "#") 
                continue
            end
            tokens = split(line)
            if length(tokens) != 2 
                continue
            end
            u, v = parse.(Int, tokens[1:2])
            if u < 1 || u > n || v < 1 || v > n
                continue
            end
            edge = u < v ? (u, v) : (v, u)
            if !(edge in seen)
                add_edge!(g, u, v)
                push!(seen, edge)
            end
        end
    end
    d = degree(g)
    isolated_nodes = Set{Int}()

    for i in 1:n
        if d[i] == 0
            add_edge!(g, i, i)
            push!(seen, (i, i))
            push!(isolated_nodes, i)
        end
    end
    A = sparse(adjacency_matrix(g))
    for i in isolated_nodes
        A[i, i] = 1
    end
    for i in 1:n
        if A[i,i] > 1
            A[i,i] = 1
        end
    end
    println("Origin data contain $(length(isolated_nodes)) isolated nodes!")

    d = degree(g)
    if minimum(d) == 0
        println("Error")
        throw(ArgumentError("Error: Graph contains isolated nodes (degree = 0)."))
    end
    if maximum(A) != 1
        println("Error")
        positions = Tuple.(findall(x -> x == 2, A))
        throw(ArgumentError("Error: Graph contains multiple edges (Aij > 1) at $positions."))
    end
    if !is_symmetric(A)
        println("Error")
        throw(ArgumentError("Error: Graph is directed (A != A')."))
    end
    println("n = $n, m = $(sum(A)/2)")
    graph = MyGraph(n, sum(A) ÷ 2, d, A, seen)
    t2 = time()
    println("Graph ready in Main Memory! [$(t2-t1)s]")
    return graph
end

function generate_resistance_parameter(n::Int, distribution::Int, min::Float64, max::Float64)
    if distribution == 1
        values = rand(Uniform(min, max), n)
    elseif distribution == 2
        mean_value = (min + max) / 2
        values = rand(Normal(mean_value, 1), n)
        values = clamp.(values, min, max)
    elseif distribution == 3
        alpha = 1.5
        u = rand(n)
        C1 = max^(1 - alpha) - min^(1 - alpha)
        values = (u .* C1 .+ min^(1 - alpha)) .^ (1 / (1 - alpha))
        values = clamp.(values, min, max)
    elseif distribution == 4
        p = 0.5              
        σ = (max - min) / 10 

        values = zeros(Float64, n)
        for i in 1:n
            if rand() < p
                values[i] = rand(Normal(min, σ))
            else
                values[i] = rand(Normal(max, σ))
            end
        end

        values = clamp.(values, min, max)
    else
        throw(ArgumentError("Invalid distribution type."))
    end
    max_value = maximum(values)
    min_value = minimum(values)
    mean_value = mean(values)
    println("Resistance parameters - Max: $max_value, Min: $min_value, Mean: $mean_value")
    return values
end

function generate_innate_opinion(n::Int, distribution::Int, min::Float64, max::Float64)
    if distribution == 1
        values = rand(Uniform(min, max), n)
    elseif distribution == 2
        mean_value = (min + max) / 2
        values = rand(Normal(mean_value, 1), n)
        values = clamp.(values, min, max)
    elseif distribution == 3
        λ = 1.0 / (max - min)
        values = rand(Exponential(1/λ), n) .+ min  
        values = clamp.(values, min, max)
    else
        throw(ArgumentError("Invalid distribution type."))
    end
    max_value = maximum(values)
    min_value = minimum(values)
    mean_value = mean(values)
    println("Innate Opinions - Max: $max_value, Min: $min_value, Mean: $mean_value, Sum: $(sum(values))")
    return values 
end

function Iterative(g::MyGraph, Da_vec::Vector{<:Real}, s::Vector{<:Real}, epsilon::Float64)
    n = g.n

    @assert length(Da_vec) == n
    @assert length(s) == n

    α = Float64.(Da_vec)
    s = Float64.(s)
    W = SparseMatrixCSC{Float64, Int}(g.A)

    @assert all(0 .< α .< 1.0) "Need 0 < α_i < 1 for all i"

    #alpha_min = minimum(α)
    alpha_min = 0.01

    d = Float64.(g.D_vec)
    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    D_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(d))
    M_sqrt = spdiagm(0 => sqrt.(1.0 .- α))
    M_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(1.0 .- α))

    H = M_sqrt * D_inv_sqrt * W * D_inv_sqrt * M_sqrt
    c = M_inv_sqrt * (α .* s)

    y = copy(c)
    y_prev = zeros(Float64, n)

    it = 0
    it_max = ceil(Int, (log(epsilon) - 0.5*log(n)) / log1p(-alpha_min))

    t1 = time()
    while norm(y - y_prev) / alpha_min >= epsilon
        it += 1
        y_prev .= y
        y = H * y + c
    end
    t2 = time()
    runtime = t2 - t1
    return runtime, it, it_max, M_sqrt * y
end

function Exact(g::MyGraph, Da_vec::Vector{<:Real}, s::Vector{<:Real})
    n = g.n

    @assert length(Da_vec) == n "length(Da_vec) must equal g.n"
    @assert length(s) == n "length(s) must equal g.n"

    α = Float64.(Da_vec)
    s = Float64.(s)

    @assert all(0 .< α .<= 1.0) "All α_i must satisfy 0 < α_i <= 1"

    d = Float64.(g.D_vec)
    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    W = SparseMatrixCSC{Float64,Int}(g.A)

    # S = D^{-1/2} W D^{-1/2}
    D_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(d))
    S = D_inv_sqrt * W * D_inv_sqrt

    # D_alpha
    Dα = spdiagm(0 => α)

    # M = I - (I - D_alpha) S
    I_n = spdiagm(0 => ones(Float64, n))
    M = I_n - (I_n - Dα) * S

    # rhs = D_alpha * s
    rhs = α .* s

    runtime = @elapsed begin
        z_exact = inv(Matrix(M)) * rhs
        global z_result = z_exact
    end

    return runtime, z_result
end

function CG(g::MyGraph, Da_vec::Vector{<:Real}, s::Vector{<:Real}, epsilon::Float64)
    n = g.n

    @assert length(Da_vec) == n
    @assert length(s) == n

    α = Float64.(Da_vec)
    s = Float64.(s)
    W = SparseMatrixCSC{Float64, Int}(g.A)

    @assert all(0 .< α .< 1.0) "Need 0 < α_i < 1 for all i"

    #alpha_min = minimum(α)
    #alpha_max = maximum(α)
    alpha_min = 0.01
    alpha_max = 0.99

    d = Float64.(g.D_vec)
    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    D_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(d))
    M_sqrt = spdiagm(0 => sqrt.(1.0 .- α))
    M_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(1.0 .- α))
    I_n = spdiagm(0 => ones(Float64, n))

    # M = I - (I-Dα)^{1/2} D^{-1/2} W D^{-1/2} (I-Dα)^{1/2}
    H = M_sqrt * D_inv_sqrt * W * D_inv_sqrt * M_sqrt
    M = I_n - H

    # c = (I-Dα)^(-1/2) Dα s
    c = M_inv_sqrt * (α .* s)

    # initialization
    y = zeros(Float64, n)
    r = copy(c)
    dir = copy(r)

    it = 0

    # theorem upper bound
    τ = (2.0 - alpha_min) / alpha_min
    sqrtτ = sqrt(τ)
    it_max = ceil(
        Int,
        log((2.0 / epsilon) * sqrt(τ * n / (1.0 - alpha_max))) /
        log((sqrtτ + 1.0) / (sqrtτ - 1.0))
    )

    t1 = time()

    while norm(r, 2) >= alpha_min * epsilon
        Md = M * dir
        rr = dot(r, r)
        denom = dot(dir, Md)

        @assert denom > 0 "CG breakdown: d' * M * d must be positive"

        a = rr / denom
        y .+= a .* dir
        r_new = r .- a .* Md

        it += 1

        if norm(r_new, 2) < alpha_min * epsilon
            r = r_new
            break
        end

        b = dot(r_new, r_new) / rr
        dir .= r_new .+ b .* dir
        r = r_new
    end

    t2 = time()
    runtime = t2 - t1

    z_hat = M_sqrt * y

    return runtime, it, it_max, z_hat
end

function verify_normalized_conservation(g, alpha, s, z; atol=1e-8, verbose=true)
    n = g.n

    @assert length(alpha) == n "length(alpha) must equal g.n"
    @assert length(s) == n "length(s) must equal g.n"
    @assert length(z) == n "length(z) must equal g.n"

    α = Float64.(alpha)
    s = Float64.(s)
    z = Float64.(z)

    @assert all(0 .< α .< 1) "Need 0 < alpha_i < 1 for all i"

    W = SparseMatrixCSC{Float64,Int}(g.A)

    d = vec(sum(W, dims=2))
    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    sqrt_d = sqrt.(d)
    x = z ./ sqrt_d
    b = 1.0 .- α

    # 1) internal conflict
    C_int = sum(α .* (z .- s).^2)

    # 2) alpha-term
    C_alpha = sum(α .* z.^2)

    # 3) corrected external term
    C_ext_tilde = 0.0
    I, J, V = findnz(triu(W, 1))   
    for k in eachindex(V)
        i = I[k]
        j = J[k]
        wij = V[k]

        term1 = b[i] * x[i] - b[j] * x[j]
        term2 = x[i] - x[j]
        C_ext_tilde += 2.0 * wij * term1 * term2
    end

    lhs = C_int + C_ext_tilde + C_alpha
    rhs = dot(s, α .* s)
    gap = lhs - rhs
    holds = abs(gap) <= atol

    if verbose
        println("C_int         = ", C_int)
        println("C_ext_tilde   = ", C_ext_tilde)
        println("C_alpha       = ", C_alpha)
        println("LHS           = ", lhs)
        println("RHS           = ", rhs)
        println("gap           = ", gap)
        println("holds?        = ", holds)
    end

    return (
        C_int = C_int,
        C_ext_tilde = C_ext_tilde,
        C_alpha = C_alpha,
        lhs = lhs,
        rhs = rhs,
        gap = gap,
        holds = holds
    )
end

function normalized_social_cost_old(g, alpha, s, z)
    n = g.n
    @assert length(alpha) == n "length(alpha) must equal g.n"
    @assert length(s) == n "length(s) must equal g.n"
    @assert length(z) == n "length(z) must equal g.n"

    α = Float64.(alpha)
    s = Float64.(s)
    z = Float64.(z)

    W = SparseMatrixCSC{Float64,Int}(g.A)
    d = vec(sum(W, dims=2))
    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    sqrt_d = sqrt.(d)
    x = z ./ sqrt_d

    C_int = sum(α .* (z .- s).^2)

    C_ext = 0.0
    I, J, V = findnz(triu(W, 1))   
    for k in eachindex(V)
        i = I[k]
        j = J[k]
        wij = V[k]
        γij = 2.0 - α[i] - α[j]
        diff = x[i] - x[j]
        C_ext += γij * wij * diff^2
    end

    return C_int + C_ext
end

function compute_zopt_normalized_fj_old(g, alpha, s)
    n = g.n
    @assert length(alpha) == n "length(alpha) must equal g.n"
    @assert length(s) == n "length(s) must equal g.n"

    α = Float64.(alpha)
    s = Float64.(s)
    @assert all(0 .< α .< 1) "Need 0 < alpha_i < 1 for all i"

    W = SparseMatrixCSC{Float64,Int}(g.A)
    d = vec(sum(W, dims=2))
    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    sqrt_d = sqrt.(d)

    rows = Int[]
    cols = Int[]
    vals = Float64[]
    deg_gamma = zeros(Float64, n)

    I, J, V = findnz(triu(W, 1))   
    for k in eachindex(V)
        i = I[k]
        j = J[k]
        wij = V[k]

        γij = (2.0 - α[i] - α[j]) * wij

        # adjacency of gamma-weighted graph
        push!(rows, i); push!(cols, j); push!(vals, γij)
        push!(rows, j); push!(cols, i); push!(vals, γij)

        deg_gamma[i] += γij
        deg_gamma[j] += γij
    end

    W_gamma = sparse(rows, cols, vals, n, n)
    L_gamma = spdiagm(0 => deg_gamma) - W_gamma

    K = spdiagm(0 => α .* d) + L_gamma
    rhs = α .* sqrt_d .* s

    x_opt = K \ rhs
    z_opt = sqrt_d .* x_opt

    return z_opt
end

function verify_poa_bound_old(g, alpha, s, z; atol=1e-8, verbose=true)
    n = g.n
    @assert length(alpha) == n "length(alpha) must equal g.n"
    @assert length(s) == n "length(s) must equal g.n"
    @assert length(z) == n "length(z) must equal g.n"

    α = Float64.(alpha)
    s = Float64.(s)
    z = Float64.(z)

    @assert all(0 .< α .< 1) "Need 0 < alpha_i < 1 for all i"

    z_opt = compute_zopt_normalized_fj(g, α, s)

    C_ne  = normalized_social_cost(g, α, s, z)
    C_opt = normalized_social_cost(g, α, s, z_opt)

    poa = C_ne / C_opt

    α_min = minimum(α)
    α_max = maximum(α)
    bound = (9.0 / 8.0) * (1.0 - α_min) / (1.0 - α_max)

    gap = poa - bound
    holds = poa <= bound + atol

    if verbose
        println("C(z_NE)       = ", C_ne)
        println("C(z_OPT)      = ", C_opt)
        println("PoA           = ", poa)
        println("Upper bound   = ", bound)
        println("Gap (PoA-B)   = ", gap)
        println("Holds?        = ", holds)
    end

    return (
        C_ne = C_ne,
        C_opt = C_opt,
        poa = poa,
        bound = bound,
        gap = gap,
        holds = holds,
        z_opt = z_opt
    )
end

function read_innate_opinion(n::Int, filename::String="./networks/556_innate_opinion.txt")
    s = zeros(Float64, n)

    open(filename, "r") do io
        for line in eachline(io)
            line = strip(line)
            isempty(line) && continue

            parts = split(line)
            length(parts) < 2 && continue

            i = parse(Int, parts[1])
            val = parse(Float64, parts[2])

            if 1 <= i <= n
                s[i] = val
            end
        end
    end

    max_value = maximum(s)
    min_value = minimum(s)
    mean_value = mean(s)
    println("Innate Opinions - Max: $max_value, Min: $min_value, Mean: $mean_value, Sum: $(sum(s))")

    return s
end

"""
Vanilla FJ:
    z_i(t+1) = (s_i + sum_j w_ij z_j(t)) / (1 + d_i)
"""
function vanilla_FJ_dynamics(g::MyGraph, s::Vector{<:Real};
    epsilon::Float64 = 1e-6,
    max_iter::Int = 100000)

    n = g.n
    @assert length(s) == n

    s = Float64.(s)
    W = SparseMatrixCSC{Float64,Int}(g.A)
    d = Float64.(g.D_vec)

    z = copy(s)
    z_new = similar(z)

    for it in 1:max_iter
        z_new .= (s .+ W * z) ./ (1.0 .+ d)

        if norm(z_new - z, 2) <= epsilon
            return copy(z_new), it
        end

        z, z_new = z_new, z
    end

    @warn "vanilla_FJ_dynamics reached max_iter without convergence."
    return copy(z), max_iter
end


"""
Conflict-normalized FJ:
    z_i(t+1) = α_i s_i + (1-α_i) sum_j (w_ij / d_i) z_j(t)
"""
function conflict_normalized_FJ_dynamics(g::MyGraph, alpha::Vector{<:Real}, s::Vector{<:Real};
    epsilon::Float64 = 1e-6,
    max_iter::Int = 100000)

    n = g.n
    @assert length(alpha) == n
    @assert length(s) == n

    α = Float64.(alpha)
    s = Float64.(s)
    @assert all(0 .< α .< 1) "Need 0 < alpha_i < 1 for all i"

    W = SparseMatrixCSC{Float64,Int}(g.A)
    d = Float64.(g.D_vec)
    @assert all(d .> 0) "Graph contains zero-degree nodes"

    D_inv = spdiagm(0 => 1.0 ./ d)

    z = copy(s)
    z_new = similar(z)

    for it in 1:max_iter
        z_new .= α .* s .+ (1.0 .- α) .* (D_inv * (W * z))

        if norm(z_new - z, 2) <= epsilon
            return copy(z_new), it
        end

        z, z_new = z_new, z
    end

    @warn "conflict_normalized_FJ_dynamics reached max_iter without convergence."
    return copy(z), max_iter
end


"""
Edge-weight normalized FJ:
    z_i(t+1) = 1/2 s_i + 1/2 sum_j w_ij / sqrt(d_i d_j) * z_j(t)
"""
function edge_weight_normalized_FJ_dynamics(g::MyGraph, s::Vector{<:Real};
    epsilon::Float64 = 1e-6,
    max_iter::Int = 100000)

    n = g.n
    @assert length(s) == n

    s = Float64.(s)
    W = SparseMatrixCSC{Float64,Int}(g.A)
    d = Float64.(g.D_vec)
    @assert all(d .> 0) "Graph contains zero-degree nodes"

    D_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(d))
    S = D_inv_sqrt * W * D_inv_sqrt

    z = copy(s)
    z_new = similar(z)

    for it in 1:max_iter
        z_new .= 0.5 .* s .+ 0.5 .* (S * z)

        if norm(z_new - z, 2) <= epsilon
            return copy(z_new), it
        end

        z, z_new = z_new, z
    end

    @warn "edge_weight_normalized_FJ_dynamics reached max_iter without convergence."
    return copy(z), max_iter
end


"""
Fully normalized FJ:
    z_i(t+1) = α_i s_i + (1-α_i) sum_j w_ij z_j(t) / sqrt(d_i d_j)
"""
function fully_normalized_FJ_dynamics(g::MyGraph, alpha::Vector{<:Real}, s::Vector{<:Real};
    epsilon::Float64 = 1e-6,
    max_iter::Int = 100000)

    n = g.n
    @assert length(alpha) == n
    @assert length(s) == n

    α = Float64.(alpha)
    s = Float64.(s)
    @assert all(0 .< α .< 1) "Need 0 < alpha_i < 1 for all i"

    W = SparseMatrixCSC{Float64,Int}(g.A)
    d = Float64.(g.D_vec)
    @assert all(d .> 0) "Graph contains zero-degree nodes"

    D_inv_sqrt = spdiagm(0 => 1.0 ./ sqrt.(d))
    S = D_inv_sqrt * W * D_inv_sqrt

    z = copy(s)
    z_new = similar(z)

    for it in 1:max_iter
        z_new .= α .* s .+ (1.0 .- α) .* (S * z)

        if norm(z_new - z, 2) <= epsilon
            return copy(z_new), it
        end

        z, z_new = z_new, z
    end

    @warn "fully_normalized_FJ_dynamics reached max_iter without convergence."
    return copy(z), max_iter
end

function compute_metrics(z::Vector{<:Real}, g::MyGraph, s::Vector{<:Real})
    n = g.n

    @assert length(z) == n
    @assert length(s) == n

    z = Float64.(z)
    s = Float64.(s)

    W = SparseMatrixCSC{Float64,Int}(g.A)
    d = Float64.(g.D_vec)

    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    avg_opinion = mean(z)

    # ===== 2. Internal Conflict =====
    internal_conflict = sum((z .- s).^2)

    # ===== 3. Disagreement =====
    disagreement = 0.0

    # ===== 4. Degree-normalized Disagreement =====
    degree_normalized_disagreement = 0.0
    I, J, V = findnz(triu(W, 1))
    for k in eachindex(V)
        i = I[k]
        j = J[k]
        wij = V[k]

        disagreement += wij * (z[i] - z[j])^2

        degree_normalized_disagreement += wij * (
            z[i] / sqrt(d[i]) - z[j] / sqrt(d[j])
        )^2
    end

    # ===== 5. Polarization =====
    z_bar = avg_opinion
    polarization = sum((z .- z_bar).^2)

    # ===== 6. Controversy =====
    controversy = sum(z.^2)

    return (
        avg_opinion = avg_opinion,
        internal_conflict = internal_conflict,
        disagreement = disagreement,
        degree_normalized_disagreement = degree_normalized_disagreement,
        polarization = polarization,
        controversy = controversy
    )
end

function normalized_social_cost(g, alpha, s, z)
    n = g.n

    α = Float64.(alpha)
    s = Float64.(s)
    z = Float64.(z)

    @assert length(α) == n
    @assert length(s) == n
    @assert length(z) == n
    @assert all(0 .< α .< 1.0)

    d = Float64.(g.D_vec)
    @assert all(d .> 0.0) "Graph contains zero-degree nodes"

    # Internal cost
    C_int = sum((α ./ (1.0 .- α)) .* (z .- s).^2)

    # Edge-normalized disagreement cost
    C_ext = 0.0
    for (i, j) in g.edge
        wij = g.A[i, j]
        diff = z[i] / sqrt(d[i]) - z[j] / sqrt(d[j])
        C_ext += 2.0 * wij * diff^2
    end

    return C_int + C_ext
end

function compute_zopt_normalized_fj(g, alpha, s)
    n = g.n

    α = Float64.(alpha)
    s = Float64.(s)

    @assert length(α) == n
    @assert length(s) == n
    @assert all(0 .< α .< 1.0)

    d = Float64.(g.D_vec)
    @assert all(d .> 0.0)

    W = SparseMatrixCSC{Float64, Int}(g.A)
    D = spdiagm(0 => d)
    L = D - W

    β = α .* d ./ (1.0 .- α)
    B = spdiagm(0 => β)

    q = s ./ sqrt.(d)

    # Social optimum in x-space:
    # (B + 2L)x = Bq
    x_opt = (B + 2.0 * L) \ (B * q)

    # Convert back to z-space
    z_opt = sqrt.(d) .* x_opt

    return z_opt
end

function verify_poa_bound(g, alpha, s, z; atol=1e-8, verbose=true)
    n = g.n
    @assert length(alpha) == n "length(alpha) must equal g.n"
    @assert length(s) == n "length(s) must equal g.n"
    @assert length(z) == n "length(z) must equal g.n"

    α = Float64.(alpha)
    s = Float64.(s)
    z = Float64.(z)

    @assert all(0 .< α .< 1.0) "Need 0 < alpha_i < 1 for all i"

    z_opt = compute_zopt_normalized_fj(g, α, s)

    C_ne  = normalized_social_cost(g, α, s, z)
    C_opt = normalized_social_cost(g, α, s, z_opt)

    poa = C_ne / C_opt

    # New canonical PoA upper bound
    bound = 9.0 / 8.0

    gap = poa - bound
    holds = poa <= bound + atol

    if verbose
        println("C(z_NE)       = ", C_ne)
        println("C(z_OPT)      = ", C_opt)
        println("PoA           = ", poa)
        println("Upper bound   = ", bound)
        println("Gap (PoA-B)   = ", gap)
        println("Holds?        = ", holds)
    end

    return (
        C_ne = C_ne,
        C_opt = C_opt,
        poa = poa,
        bound = bound,
        gap = gap,
        holds = holds,
        z_opt = z_opt
    )
end


# network = 556
# network = 1576
# network = 1858
 network = 2426
# network = 2888
# network = 58228
# network = 105138
# network = 154908
# network = 204473
# network = 1134890
# network = 2523386
# network = 3072441
# network = 10690276


resistance_parameter_distribution = 1
alpha_min = 0.01
alpha_max = 0.99

innate_opinion_distribution = 1
s_min = 0.0
s_max = 1.0

error_bound = 1e-8

function error_analysis()
    filename = "./networks/"*string(network)*".txt" 
    g = read_graph(network, filename)

    Da_vec = generate_resistance_parameter(g.n,resistance_parameter_distribution,alpha_min,alpha_max)
    s = generate_innate_opinion(g.n,innate_opinion_distribution,s_min,s_max)
    #s = read_innate_opinion(g.n)

    runtime_PI, it_PI, it_max_PI, z_PI = Iterative(g,Da_vec,s,error_bound)
    runtime_CG, it_CG, it_max_CG, z_CG = CG(g, Da_vec, s, error_bound)
    
    runtime_EX, z_EX = Exact(g,Da_vec,s)

    println("===== Iterative Method =====")
    println("Runtime: ", runtime_PI, " seconds")
    println("Iterations used: ", it_PI)
    println("Theoretical t_max: ", it_max_PI)
    println("L2 norm error: ", norm(z_PI - z_EX, 2))

    println("\n===== Exact Method =====")
    println("Runtime: ", runtime_EX, " seconds")

    println("\n===== CG =====")
    println("runtime = ", runtime_CG)
    println("it = ", it_CG)
    println("it_max = ", it_max_CG)
    println("error = ", norm(z_CG - z_EX, 2))


    res = verify_normalized_conservation(g, Da_vec, s, z_EX; atol=1e-8, verbose=true)

    println("C_int   = ", res.C_int)
    println("C_ext   = ", res.C_ext_tilde)
    println("C_alpha = ", res.C_alpha)
    println("LHS     = ", res.lhs)
    println("RHS     = ", res.rhs)
    println("gap     = ", res.gap)
    println("holds?  = ", res.holds)

    res = verify_poa_bound(g, Da_vec, s, z_EX)

    println(res.poa)
    println(res.bound)
    println(res.holds)
end

function efficiency_analysis()
    filename = "./networks/" * string(network) * ".txt"
    g = read_graph(network, filename)

    Da_vec = generate_resistance_parameter(
        g.n,
        resistance_parameter_distribution,
        alpha_min,
        alpha_max
    )
    s = generate_innate_opinion(
        g.n,
        innate_opinion_distribution,
        s_min,
        s_max
    )

    # Use PI as the reference solution on large graphs
    runtime_PI, it_PI, it_max_PI, z_PI = Iterative(g, Da_vec, s, error_bound)
    runtime_CG, it_CG, it_max_CG, z_CG = CG(g, Da_vec, s, error_bound)

    err_CG = norm(z_CG - z_PI, 2)

    println("===== Iterative Method (Reference) =====")
    println("Runtime: ", runtime_PI, " seconds")
    println("Iterations used: ", it_PI)
    println("Theoretical t_max: ", it_max_PI)

    println("\n===== CG =====")
    println("Runtime: ", runtime_CG, " seconds")
    println("Iterations used: ", it_CG)
    println("Theoretical t_max: ", it_max_CG)
    println("L2 norm error w.r.t. PI: ", err_CG)

    return (
        runtime_PI = runtime_PI,
        it_PI = it_PI,
        it_max_PI = it_max_PI,
        runtime_CG = runtime_CG,
        it_CG = it_CG,
        it_max_CG = it_max_CG,
        err_CG = err_CG
    )
end

function parameter_analysis()
    filename = "./networks/"*string(network)*".txt" 
    g = read_graph(network, filename)

    Da_vec = generate_resistance_parameter(g.n,resistance_parameter_distribution,alpha_min,alpha_max)
    alpha = copy(Da_vec)
    #s = generate_innate_opinion(g.n,innate_opinion_distribution,s_min,s_max)
    s = read_innate_opinion(g.n)

    z1, it1 = vanilla_FJ_dynamics(g, s; epsilon=1e-8)
    z2, it2 = conflict_normalized_FJ_dynamics(g, alpha, s; epsilon=1e-8)
    z3, it3 = edge_weight_normalized_FJ_dynamics(g, s; epsilon=1e-8)
    z4, it4 = fully_normalized_FJ_dynamics(g, alpha, s; epsilon=1e-8)

    res = verify_poa_bound(g, Da_vec, s, z4)

    println(res.poa)
    println(res.bound)
    println(res.holds)

    m1 = compute_metrics(z1, g, s)
    m2 = compute_metrics(z2, g, s)
    m3 = compute_metrics(z3, g, s)
    m4 = compute_metrics(z4, g, s)

    println("==============================================================================================")
    println(rpad("Model", 25),
            rpad("it", 8),
            rpad("avg", 12),
            rpad("IC", 12),
            rpad("D", 12),
            rpad("D_norm", 14),
            rpad("P", 12),
            rpad("C", 12))
    println("----------------------------------------------------------------------------------------------")

    function print_row(name, it, m)
        println(
            rpad(name, 25),
            rpad(it, 8),
            rpad(round(m.avg_opinion, digits=6), 12),
            rpad(round(m.internal_conflict, digits=6), 12),
            rpad(round(m.disagreement, digits=6), 12),
            rpad(round(m.degree_normalized_disagreement, digits=6), 14),
            rpad(round(m.polarization, digits=6), 12),
            rpad(round(m.controversy, digits=6), 12)
        )
    end

    print_row("Vanilla FJ", it1, m1)
    print_row("Conflict Norm FJ", it2, m2)
    print_row("Edge Norm FJ", it3, m3)
    print_row("Full Norm FJ", it4, m4)

    println("==============================================================================================")
end

function algorithm_analysis()
    filename = "./networks/" * string(network) * ".txt"
    g = read_graph(network, filename)

    Da_vec = generate_resistance_parameter(g.n, resistance_parameter_distribution, alpha_min, alpha_max)
    s = generate_innate_opinion(g.n, innate_opinion_distribution, s_min, s_max)

    # iterative
    runtime_PI, it_PI, it_max_PI, z_PI = Iterative(g, Da_vec, s, 1e-8)

    # CG
    runtime_CG, it_CG, it_max_CG, z_CG = CG(g, Da_vec, s, 1e-8)

    # exact only when n < 30000
    runtime_EX = "-"
    err_PI = "-"
    err_CG = "-"

    if g.n < 30000
        runtime_EX_val, z_EX = Exact(g, Da_vec, s)
        runtime_EX = string(runtime_EX_val)
        err_PI = string(norm(z_PI - z_EX, 2))
        err_CG = string(norm(z_CG - z_EX, 2))
    end

    out_file = "algorithm_analysis_results.txt"

    open(out_file, "a") do io
        println(io,
            string(g.n), " ",
            runtime_EX, " ",
            string(runtime_PI), " ",
            string(it_PI), " ",
            string(it_max_PI), " ",
            err_PI, " ",
            string(runtime_CG), " ",
            string(it_CG), " ",
            string(it_max_CG), " ",
            err_CG
        )
    end
end

#error_analysis()
#efficiency_analysis()
#parameter_analysis()
algorithm_analysis()