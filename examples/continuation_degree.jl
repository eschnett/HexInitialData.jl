# Degree continuation for a close binary: the same pair on the same mesh at a sequence of
# polynomial degrees, each degree started from the last one's solution, with the physical
# diagnostics after every degree and a table of them at the end. It shows how the constraint
# violation, the ADM mass and the horizon masses converge in p at a fixed separation, which is
# how a surprising mass is confirmed before it is reported (`CODE.md`, "Accuracy and
# diagnostics").
#
# Two SpEC superposed-Kerr-Schild holes (`SuperposedKerrSchildSpEC`), non-spinning and at
# rest, on the asymmetric two-hole mortar mesh compactified to i⁰, with the isolated-horizon
# excision conditions (Cook–Pfeiffer θ = 0 Robin on ψ and the no-shear shift), solved by
# matrix-free Newton–Krylov with the dogleg globalization. Each excision sphere is its hole's
# horizon, `R = 2 m`. The first degree starts from the free data (`init = :seed`); every later
# one from `transfer_solution` of the degree before.
#
#     julia -t 8 --project=. examples/continuation_degree.jl [key=value …]
#
#   pseq=2,3,4       the degrees, in order
#   x1=-1.5 x2=1.5   the holes' positions on the x axis
#   m1=0.5 m2=0.5    their bare masses (they sum to 1 by convention)
#   width=           the attenuation width of both holes; unset, each hole's is its distance
#                    from the origin (`width=Inf` superposes the holes unattenuated)
#   M=4 M_f=4 M_h=4 M_i=4 M_s=4
#                    cells per side of each hole's cube and of the far field, and radial cells
#                    about the excision spheres, in the inner shell and in the outer shell
#   tol=1e-10        Newton's tolerance on the residual ‖R‖
#   verbose=1        Newton's progress at every step
#
# The default mesh has 18 560 elements: 152 055 DOFs a field at p = 2, 509 073 at p = 3 and
# 1.2 million at p = 4, which is a compute node's size. A laptop's size is
# `M_f=2 M_h=1 M_i=1 M_s=1` (1 840 elements; 16 271, 53 189 and 124 003 DOFs a field).
#
# A pair this close sits near the compactness ceiling of the superposed data, so a degree
# need not converge; the ladder goes on from what it reached, and the table says so. The
# residual can also stop falling above `tol`: at the laptop's size it stalls near `1.3e-8`,
# which `tol=1e-7` accepts.

using HexInitialData
using HexMeshes: make_asymmetric_two_hole_ball_mortar_mesh
using HexCGSEM: DofHandler, ReferenceElement
using StaticArrays: SVector
using Printf

const OPT = Dict(split(a, "="; limit = 2) |> (kv -> kv[1] => kv[2]) for a in ARGS)
opt(k, d) = get(OPT, k, d)
pseq = parse.(Int, split(opt("pseq", "2,3,4"), ","))
x1 = parse(Float64, opt("x1", "-1.5"));  x2 = parse(Float64, opt("x2", "1.5"))
m1 = parse(Float64, opt("m1", "0.5"));   m2 = parse(Float64, opt("m2", "0.5"))
w1 = parse(Float64, opt("width", string(abs(x1))))
w2 = parse(Float64, opt("width", string(abs(x2))))
M   = parse(Int, opt("M", "4"));    M_f = parse(Int, opt("M_f", "4"))
M_h = parse(Int, opt("M_h", "4"));  M_i = parse(Int, opt("M_i", "4"));  M_s = parse(Int, opt("M_s", "4"))
tol = parse(Float64, opt("tol", "1e-10"));  verbose = opt("verbose", "1") == "1"

x1 < x2 || error("x1 must be left of x2 (x1 = $x1, x2 = $x2)")
issorted(pseq; lt = ≤) || error("pseq must increase (pseq = $pseq)")
R1, R2 = 2m1, 2m2                       # each excision sphere is its hole's horizon
d = x2 - x1
d > R1 + R2 || error("the excision spheres overlap: d = $d, R1 + R2 = $(R1 + R2)")

metric = SuperposedKerrSchildSpEC([(mass = m1, position = (x1, 0.0, 0.0), width = w1),
                                   (mass = m2, position = (x2, 0.0, 0.0), width = w2)])
mesh = make_asymmetric_two_hole_ball_mortar_mesh(Float64, R1, R2, Inf, x1, x2, M; M_f, M_h, M_i, M_s,
                                                 inner_bc = :dirichlet)

@printf("Degree continuation: superposed Kerr-Schild (SpEC), m = (%.3f, %.3f) at x = (%.3f, %.3f), widths (%g, %g)\n",
        m1, m2, x1, x2, w1, w2)
@printf("asymmetric two-hole mortar mesh to i⁰, R = (%.3f, %.3f), M=%d M_f=%d M_h=%d M_i=%d M_s=%d: Ne = %d\n",
        R1, R2, M, M_f, M_h, M_i, M_s, mesh.Ne)
@printf("isolated-horizon excision conditions, matrix-free Newton–Krylov to ‖R‖ ≤ %.0e; degrees %s; %d threads\n\n",
        tol, join(pseq, ", "), Threads.nthreads())
flush(stdout)

# A horizon of the solved data, searched from `origin` at radius `r_guess`: whether the finder
# converged, the expansion's norm |Θ| on the surface it found (a horizon only if that is
# small), its areal radius, irreducible mass and spin.
function horizon(U, dof, refel, origin, r_guess)
    hor = try
        apparent_horizon(metric, U, dof, mesh, refel; origin, lmax = 10, r_guess, maxiters = 400)
    catch
        return (; found = false, Θ = Inf, R_areal = NaN, M_irr = NaN, J = NaN)
    end
    q = horizon_quantities(metric, hor, U, dof, mesh, refel)
    return (; found = q.success, Θ = hor.H_norm, R_areal = sqrt(hor.area / 4π), M_irr = q.irreducible_mass,
            J = q.spin)
end
const TRAPPED = 1.0e-4                   # |Θ| below this: a marginally trapped surface
function print_horizon(label, h)
    if h.found
        @printf("    %-6s horizon: M_irr = %.6f   J = %.3e   R_areal = %.4f   |Θ| = %.1e%s\n", label, h.M_irr,
                h.J, h.R_areal, h.Θ, h.Θ < TRAPPED ? "" : "  (not trapped)")
    else
        @printf("    %-6s horizon: the finder did not converge\n", label)
    end
end

rows = NamedTuple[]
U_prev = dof_prev = refel_prev = nothing
for p in pseq
    global U_prev, dof_prev, refel_prev
    refel = ReferenceElement(Float64, p)
    dof = DofHandler(mesh, p)
    @printf("p = %d: %d DOFs a field\n", p, dof.ndofs)
    flush(stdout)
    u0 = U_prev === nothing ? nothing :
         transfer_solution(U_prev, dof_prev, mesh, dof, mesh, refel, metric; refel_old = refel_prev)
    t = @elapsed sol = solve_xcts(metric, mesh, p; mortar = true, horizon_bc = true, shift_bc = true,
                                  linear = :matrix_free, globalization = :dogleg, init = :seed, u0, tol, verbose)
    res = sol.result.history
    @printf("    %s in %d Newton steps, ‖R‖ %.2e → %.2e   (%.0f s)\n",
            sol.result.converged ? "converged" : "NOT converged", sol.result.iters, res[1], res[end], t)

    # The ADM constraints of the solved data, by a code path that shares nothing with the
    # operator solved above; the i⁰ layer is left out.
    cons = constraint_norms(metric, mesh, refel; source = :solved, U = sol.U, dof = sol.dof, weighting = :element)
    @printf("    independent ADM constraints: L²(H) = %.2e   L²(M) = %.2e\n", cons.L2_H, cons.L2_M)

    # The ADM mass and momenta at i⁰ (Richardson extrapolation in the radius).
    adm = adm_quantities(metric, sol.U, sol.dof, mesh, refel)
    @printf("    M_ADM = %.6f   P_ADM = (%.2e, %.2e, %.2e)   J_ADM = (%.2e, %.2e, %.2e)\n", adm.M_ADM,
            adm.P_ADM..., adm.J_ADM...)

    # Each hole's horizon from its center, and a common one from the origin: a surface there
    # counts only if it is trapped and encloses both holes.
    h1 = horizon(sol.U, sol.dof, refel, SVector(x1, 0.0, 0.0), 1.1 * R1)
    h2 = horizon(sol.U, sol.dof, refel, SVector(x2, 0.0, 0.0), 1.1 * R2)
    hc = horizon(sol.U, sol.dof, refel, SVector(0.0, 0.0, 0.0), max(0.7 * d, 1.2))
    print_horizon("hole 1", h1)
    print_horizon("hole 2", h2)
    common = hc.found && hc.Θ < TRAPPED && hc.R_areal > 1.1 * max(abs(x1), abs(x2))
    if common
        print_horizon("common", hc)
    else
        println("    no common horizon", hc.found ? @sprintf(" (a surface with R_areal = %.4f, |Θ| = %.1e)",
                                                            hc.R_areal, hc.Θ) : "")
    end
    println()
    flush(stdout)

    push!(rows, (; p, ndofs = dof.ndofs, converged = sol.result.converged, iters = sol.result.iters,
                 res = res[end], H = cons.L2_H, Mc = cons.L2_M, M_ADM = adm.M_ADM, M1 = h1.M_irr, M2 = h2.M_irr,
                 Mcommon = common ? hc.M_irr : NaN, t))
    U_prev, dof_prev, refel_prev = sol.U, dof, refel
end

# The ladder at a glance. The last column is the change of M_ADM from the degree before: the
# estimate of its error that the ladder gives.
@printf("%2s  %9s  %-5s  %5s  %9s  %9s  %9s  %10s  %10s  %10s  %10s  %9s  %6s\n", "p", "DOFs", "conv.", "steps",
        "‖R‖", "L²(H)", "L²(M)", "M_ADM", "M_irr 1", "M_irr 2", "M_irr com.", "ΔM_ADM", "time")
for (i, r) in enumerate(rows)
    @printf("%2d  %9d  %-5s  %5d  %9.2e  %9.2e  %9.2e  %10.6f  %10.6f  %10.6f  %10s  %9s  %5.0fs\n", r.p, r.ndofs,
            r.converged ? "yes" : "NO", r.iters, r.res, r.H, r.Mc, r.M_ADM, r.M1, r.M2,
            isnan(r.Mcommon) ? "-" : @sprintf("%.6f", r.Mcommon),
            i == 1 ? "-" : @sprintf("%.2e", r.M_ADM - rows[i - 1].M_ADM), r.t)
end
