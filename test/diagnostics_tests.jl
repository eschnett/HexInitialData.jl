# M2 verification: physical diagnostics on the SKS free data. Confirms
#   (a) a single hole with width = Inf reproduces the bare Kerr-Schild metric,
#   (b) the apparent-horizon finder + Korzyński spin recover the analytic Kerr
#       horizon: area = 8π M r₊, Christodoulou mass = M, spin J = M a, axis = ẑ.
# Since the M1 solve reproduces ψ_exact to ~1e-11, these analytic-background values
# equal the constructed solution's horizon mass and spin to that accuracy.

using Test
using HexInitialData
using SpacetimeMetrics: metric, KerrSchild
using HexMeshes: make_shell_mesh, make_two_hole_ball_mortar_mesh, element_point_and_jac, locate_point,
                 tensor_interp_grad
using HexCGSEM: ReferenceElement, DofHandler
using StaticArrays: SVector
using Random: Xoshiro

@testset "diagnostics: horizon mass & spin" begin
    # (a) single-hole limit reproduces bare Kerr-Schild.
    M, a = 1.0, 0.6
    sks = SuperposedKerrSchild([(mass = M, spin = a, width = Inf)])
    ks = KerrSchild(M, a)
    for xyz in (SVector(2.3, 0.4, -0.7), SVector(-1.8, 2.1, 0.9))
        x = SVector(0.3, xyz[1], xyz[2], xyz[3])
        @test metric(sks, x) ≈ metric(ks, x)
    end

    # (b) Schwarzschild horizon: area = 16π M², Christodoulou mass = M, spin = 0.
    q0 = horizon_quantities(SuperposedKerrSchild([(mass = 1.0,)]); r_guess = 2.2)
    @test q0.success
    @test isapprox(q0.area, 16π * 1.0^2; rtol = 1e-3)
    @test isapprox(q0.christodoulou_mass, 1.0; rtol = 1e-3)
    @test abs(q0.spin) < 1e-3

    # (b) Kerr a = 0.6: area = 8π M r₊, Christodoulou mass = M, spin = M a, axis = ẑ.
    r₊ = M + sqrt(M^2 - a^2)
    q = horizon_quantities(sks; r_guess = 1.05 * r₊)
    @test q.success
    @test isapprox(q.area, 8π * M * r₊; rtol = 1e-3)
    @test isapprox(q.christodoulou_mass, M; rtol = 1e-3)
    @test isapprox(q.spin, M * a; rtol = 1e-3)
    @test isapprox(abs.(q.spin_axis), SVector(0.0, 0.0, 1.0); atol = 1e-2)

    # (c) when the finder does not converge there is no real horizon: report
    # success=false with NaN fields WITHOUT running the Korzyński Ricci flow on a
    # garbage surface (which would iterate to underflow and throw). A tiny r_guess
    # with few iterations fails to find the Kerr horizon at r₊ ≈ 1.8.
    qf = horizon_quantities(sks; r_guess = 0.05, lmax = 8, maxiters = 5)
    @test !qf.success
    @test isnan(qf.area)
    @test isnan(qf.christodoulou_mass)
    @test isnan(qf.spin)
end

@testset "diagnostics on solved data" begin
    # The solved-data finder reconstructs (γ,∂γ,K) from a SOLVED coupled solution and
    # recovers the horizon. Single Schwarzschild BH, excision strictly inside the
    # horizon (R1 = 1.5 < r₊ = 2) so the finder samples within the domain; the solved
    # data reproduces the background, so M_irr → 1 and area → 16π.
    m = SuperposedKerrSchild([(mass = 1.0,)])
    p = 4
    mesh = make_shell_mesh(Float64, 1.5, Inf, 2; M_r = 2, inner_bc = :dirichlet)
    sol = solve_xcts(m, mesh, p; init = :seed, linear = :lu)
    refel = ReferenceElement(Float64, p)

    # point-wise reconstruction matches the background to the solve accuracy
    xchk = SVector(2.2, 0.3, -0.4)
    γs, _, Ks = HexInitialData._solved_geometry(m, sol.U, sol.dof, mesh, refel, xchk)
    fb = HexInitialData.adm_fields(m, xchk)
    @test maximum(abs, γs - fb.γ) < 1e-3
    @test maximum(abs, Ks - fb.K) < 1e-2

    # solved-data horizon recovers Schwarzschild: area = 16π, M_irr = 1, spin ≈ 0
    q = horizon_quantities(m, sol.U, sol.dof, mesh, refel; lmax = 8, r_guess = 2.0, maxiters = 300)
    @test q.success
    @test isapprox(q.area, 16π; rtol = 2e-3)
    @test isapprox(q.irreducible_mass, 1.0; rtol = 2e-3)
    @test abs(q.spin) < 5e-3
end

# The horizon finder and the spin evaluate a provider once per surface when it accepts an
# array of points and once per point otherwise. A provider that took only points would
# lose the threads; one that took only arrays would break the older, pointwise versions;
# one whose two forms disagreed, or whose cache answered for another surface, would move
# the horizon or its spin.
@testset "diagnostics: providers take a surface or a point, and agree" begin
    m = SuperposedKerrSchild([(mass = 1.0, spin = 0.6)])
    Xs = [SVector(1.5 + 0.2i, 0.3j - 0.4, 0.1i * j - 0.5) for i in 1:5, j in 1:4]
    probe = Matrix{SVector{3, Float64}}(undef, 0, 0)
    close(a, b) = size(a) == size(b) && all(isapprox.(a, b; rtol = 1e-13, atol = 1e-15))

    f = HexInitialData._SurfaceField(x -> HexInitialData.extrinsic_curvature(m, x))
    @test applicable(f, probe)
    @test applicable(f, Xs[1])
    @test close(f(Xs), map(x -> HexInitialData.extrinsic_curvature(m, x), Xs))
    @test f(Xs[3]) == HexInitialData.extrinsic_curvature(m, Xs[3])

    c = HexInitialData._SurfaceCache(x -> (HexInitialData.spatial_metric(m, x), HexInitialData.extrinsic_curvature(m, x)))
    γ = HexInitialData._SurfaceComponent(c, 1)
    K = HexInitialData._SurfaceComponent(c, 2)
    @test applicable(γ, probe) && applicable(K, probe)
    @test close(γ(Xs), map(x -> HexInitialData.spatial_metric(m, x), Xs))
    Y = c.Y
    @test close(K(Xs), map(x -> HexInitialData.extrinsic_curvature(m, x), Xs))
    @test c.Y === Y                                   # the same surface: no second evaluation
    Xs2 = Xs .+ Ref(SVector(0.1, 0.0, 0.0))
    @test close(K(Xs2), map(x -> HexInitialData.extrinsic_curvature(m, x), Xs2))   # another surface
    @test γ(Xs2[2]) == HexInitialData.spatial_metric(m, Xs2[2])
end

# Points of every kind for the evaluator: inside elements and on their faces, edges and
# corners (`ξ` of zeros and ones), and inside the excised spheres of `centers`.
function _evaluator_points(rng, mesh, centers, R1)
    ξs = [SVector(ntuple(a -> a > k ? rand(rng) : rand(rng, (0.0, 1.0)), 3)) for k in 0:3 for _ in 1:15]
    Xs = [element_point_and_jac(mesh, rand(rng, 1:(mesh.Ne)), ξ)[1] for ξ in ξs]
    return vcat(filter(x -> all(isfinite, x), Xs), [c + 0.6R1 * SVector(0.6, 0.0, 0.8) for c in centers])
end

# Evaluates at every point of `Xs`; the sum goes to `out`, since a returned number may be
# boxed, which `@allocated` would count.
function _evaluate_all!(out, m, U, dof, mesh, refel, Xs)
    s = 0.0
    for x in Xs
        f = solved_spacetime(m, U, dof, mesh, refel, x)
        s += f.α + f.dα[1] + f.β[1] + f.dβ[1, 2] + f.γ[1, 2] + f.∂γ[1, 2, 3] + f.K[1, 2]
    end
    out[1] = s
    return nothing
end
_evaluation_bytes(args...) = @allocated _evaluate_all!(args...)

# A caller evaluates the solution at about 1e8 points from all its threads. An evaluation
# that allocated (27 kB a point at p = 10, once) would leave them waiting for the
# garbage collector, and one whose type is not inferred makes the caller allocate too. An
# evaluator of its own, instead of HexMeshes' interpolation, could also drift from it:
# another node order, or another element on a shared face.
@testset "solved_spacetime allocates nothing and is HexMeshes' interpolation" begin
    rng = Xoshiro(3)
    d = 4.0; R1 = 0.5
    cs = [SVector(d / 2, 0.0, 0.0), SVector(-d / 2, 0.0, 0.0)]
    m2 = harmonic_holes_free_data([0.5, 0.3], [0.0, 0.2], cs, [SVector(0.0, 0.1, 0.0), SVector(0.05, -0.1, 0.0)],
                                  [4.0, 3.0])
    pair = make_two_hole_ball_mortar_mesh(Float64, R1, Inf, d, 2; M_f = 2, M_h = 1, M_i = 1, M_s = 1,
                                          inner_bc = :dirichlet)
    m1 = SuperposedKerrSchild([(mass = 1.0, spin = 0.6)])
    shell = make_shell_mesh(Float64, 1.5, Inf, 1; M_r = 2, inner_bc = :dirichlet)
    # The last degree has more nodes than the evaluator holds without the heap: only the
    # agreement holds there.
    for (m, mesh, centers, R, p) in ((m2, pair, cs, R1, 2), (m1, shell, [zero(cs[1])], 1.5, 10),
                                     (m1, shell, [zero(cs[1])], 1.5, HexInitialData._MAX_NODES))
        dof = DofHandler(mesh, p)
        refel = ReferenceElement(Float64, p)
        U = 1 .+ 1e-2 .* rand(rng, 5 * dof.ndofs)
        Xs = _evaluator_points(rng, mesh, centers, R)
        args = (m, U, dof, mesh, refel)

        agree = map(Xs) do x
            e, ξ = locate_point(mesh, x)
            e == 0 && return solved_spacetime(args..., x).γ == HexInitialData.adm_fields(m, x).γ
            v, G = HexInitialData._interp_fields(U, dof, e, ξ, refel.nodes)
            s = solved_spacetime(args..., x)
            fields = all(1:5) do k
                ue = reshape(U[(k - 1) * dof.ndofs .+ dof.local2global[:, e]], p + 1, p + 1, p + 1)
                (v[k], G[k, :]) == tensor_interp_grad(ue, ξ..., refel.nodes)
            end
            return fields && s.α == v[5] / v[1] && s.β == v[SVector(2, 3, 4)]
        end
        @test all(agree)
        @test count(x -> locate_point(mesh, x)[1] == 0, Xs) == length(centers)

        p < HexInitialData._MAX_NODES || continue
        @test isconcretetype(Base.promote_op(solved_spacetime, typeof.(args)..., eltype(Xs)))
        out = [0.0]
        _evaluation_bytes(out, args..., Xs)               # compile
        @test _evaluation_bytes(out, args..., Xs) == 0
    end
end
