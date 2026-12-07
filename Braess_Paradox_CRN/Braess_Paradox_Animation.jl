###########################################################################
## Stochastic flow animation of the Braess network, with running-average plot
##
## Top:    the network with and without the bridge. Lines = edges (blue = buffered,
##         grey = congested enzyme step, dashed orange = bridge); each edge carries its
##         reactions and its running average <J>. Dots are NET reaction events from a
##         Gillespie run, so their rate fluctuates with the instantaneous current.
## Bottom: running average <J_B>(t) = (net B made by time t)/t for both runs, with the
##         deterministic (mass-action) values as dashed references.
##
## Time first runs at a steady pace (0 -> t_lin), then speeds up geometrically to t_rec so
## the averages can be seen converging. As it speeds up, one dot stands for 1, 10, 100 ...
## net events; the current value is shown at the top.
##
## Usage (uses ComputePropensities / UpdateState from Braess_Paradox_functions.jl):
##     include("Braess_Paradox_functions.jl")
##     include("Braess_stochastic_animation.jl")
##     tr0 = record_edge_counts(rateVec_nobridge, [129,0,6,1,129,0,6,1]; t_burn=300.0, t_rec=3000.0)
##     tr1 = record_edge_counts(rateVec_bridge,   [42,0,6,1,42,0,6,1];   t_burn=300.0, t_rec=3000.0)
##     animate_stochastic(tr0, tr1; t_rec=3000.0, filename="braess_stochastic_flow.gif")
## Psi = [nX',nE1,nC1,nZ',nY',nE2,nC2,nZ]; the starting states above are near steady state for V = 1.
###########################################################################
using LinearAlgebra
using Printf
using Random
using PyPlot
using PyCall
const mpl_animation = pyimport("matplotlib.animation")
const mpl_patches   = pyimport("matplotlib.patches")
const mpl_lines     = pyimport("matplotlib.lines")

# Jsd index => forward reaction number in your 1..18 list (the reverse is +1)
const EDGE_RXN = Dict(1 => 1, 4 => 7, 5 => 9, 8 => 15, 9 => 17)
const EDGE_IDS = [1, 4, 5, 8, 9]

"""
Gillespie run. Returns the NET event count of each edge (forward minus reverse firings since
the end of the burn-in), sampled every `dt` time units. Storing counts on a grid instead of
every event keeps memory small: the near-equilibrium steps fire millions of times.
"""
function record_edge_counts(rateVec, Psi_start; t_burn=300.0, t_rec=3000.0, dt=0.02)
    Psi = copy(Psi_start); t = 0.0; Tend = t_burn + t_rec
    fwd = Dict(EDGE_RXN[e] => j for (j, e) in enumerate(EDGE_IDS))
    rev = Dict(EDGE_RXN[e] + 1 => j for (j, e) in enumerate(EDGE_IDS))
    nS = floor(Int, t_rec/dt) + 1
    counts = zeros(Int, nS, length(EDGE_IDS)); cnt = zeros(Int, length(EDGE_IDS))
    s = 1; next_sample = t_burn
    while t < Tend
        PropVec = ComputePropensities(Psi, rateVec)
        PropSum = sum(PropVec)
        t += log(1/rand())/PropSum
        while next_sample <= t && s <= nS          # record counts before applying this event
            counts[s, :] .= cnt; s += 1; next_sample = t_burn + (s - 1)*dt
        end
        rxn = findfirst(rand()*PropSum .< cumsum(PropVec))
        Psi = UpdateState(Psi, rxn)
        if t >= t_burn
            haskey(fwd, rxn) && (cnt[fwd[rxn]] += 1)
            haskey(rev, rxn) && (cnt[rev[rxn]] -= 1)
        end
    end
    s <= nS && (counts[s:end, :] .= cnt')
    return (dt=dt, N=Dict(e => counts[:, j] for (j, e) in enumerate(EDGE_IDS)))
end
net_at(Ns, dt, t) = Ns[clamp(floor(Int, t/dt) + 1, 1, length(Ns))]

# ---------------- style ----------------
const C_NB = "#2b3f8c"      # no-bridge colour (navy)
const C_BR = "#d9692a"      # bridge colour (orange)
const NODE_XY = Dict(:A => (0.0, 1.0), :Z => (-1.0, 0.0), :Zp => (1.0, 0.0), :B => (0.0, -1.0))
const NODE_TXT = Dict(:A => "A", :Z => "Z", :Zp => "Z′", :B => "B")
const CHEMOSTAT = Dict(:A => true, :Z => false, :Zp => false, :B => true)
# sgn flips the recorded net count so dots run from -> to (the bridge is recorded as Z -> Z')
const EDGES = [ (from=:A,  to=:Z,  idx=1, kind=:buffered,  sgn= 1),
                (from=:A,  to=:Zp, idx=4, kind=:congested, sgn= 1),
                (from=:Zp, to=:B,  idx=5, kind=:buffered,  sgn= 1),
                (from=:Z,  to=:B,  idx=8, kind=:congested, sgn= 1),
                (from=:Zp, to=:Z,  idx=9, kind=:bridge,    sgn=-1) ]
const RXN_TEX = Dict(
    1 => raw"$[\mathrm{A}] + [\mathrm{X}] \rightleftharpoons \mathrm{X'} + \mathrm{Z}$" * "\n" * raw"$\mathrm{X'} \rightleftharpoons \varnothing$",
    4 => raw"$[\mathrm{A}] + \mathrm{E}_1 \rightleftharpoons \mathrm{C}_1$" * "\n" * raw"$\mathrm{C}_1 \rightleftharpoons \mathrm{E}_1 + \mathrm{Z'}$",
    5 => raw"$\mathrm{Z'} + [\mathrm{Y}] \rightleftharpoons \mathrm{Y'} + [\mathrm{B}]$" * "\n" * raw"$\mathrm{Y'} \rightleftharpoons \varnothing$",
    8 => raw"$\mathrm{Z} + \mathrm{E}_2 \rightleftharpoons \mathrm{C}_2$" * "\n" * raw"$\mathrm{C}_2 \rightleftharpoons \mathrm{E}_2 + [\mathrm{B}]$",
    9 => raw"$\mathrm{Z} \rightleftharpoons \mathrm{Z'}$")
const STYLE = Dict(:buffered  => (line="#a9c1ea", dot="#1d3f8f", ls="-",  lw=7.0),
                   :congested => (line="#d3d3d3", dot="#3b3b3b", ls="-",  lw=7.0),
                   :bridge    => (line="#f3b685", dot=C_BR,      ls="--", lw=3.5))
const NODE_R = 0.16

function set_style!()
    rcParams = PyDict(PyPlot.matplotlib."rcParams")
    rcParams["font.family"] = "serif"
    rcParams["font.serif"] = ["STIXGeneral", "DejaVu Serif"]
    rcParams["mathtext.fontset"] = "stix"
end

function frame_times(t_rec, nfr, f_lin, t_lin)
    return [f <= f_lin ? t_lin*f/f_lin : t_lin*(t_rec/t_lin)^((f - f_lin)/(nfr - 1 - f_lin)) for f in 0:nfr-1]
end
# events represented by one dot, so that roughly <= 1 dot per frame is launched per edge
dot_k(Δt; rate=0.8, per_frame=0.7) = (x = rate*Δt; x <= per_frame ? 1 : 10^ceil(Int, log10(x/per_frame)))

function draw_network!(ax, tr, title, tint, tcolor, has_bridge; rxn_fontsize=19, j_fontsize=16)
    ax.set_xlim(-2.3, 2.3); ax.set_ylim(-1.7, 1.95); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(mpl_patches.FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0,rounding_size=0.04",
                 transform=ax.transAxes, fc=tint, ec="black", lw=1.4, zorder=0, clip_on=false))
    ax.text(0.04, 0.955, title, transform=ax.transAxes, fontsize=17, fontweight="bold", color=tcolor, va="top")
    items = []
    for e in EDGES
        e.kind == :bridge && !has_bridge && continue
        st = STYLE[e.kind]
        p = collect(NODE_XY[e.from]); q = collect(NODE_XY[e.to])
        ax.plot([p[1], q[1]], [p[2], q[2]], color=st.line, lw=st.lw, ls=st.ls, solid_capstyle="round", zorder=1)
        u = (q - p)/norm(q - p); start = p + NODE_R*u; len = norm(q - p) - 2NODE_R
        mid = start + 0.5len*u; nrm = [-u[2], u[1]]
        if e.kind == :bridge
            jpos = mid + [0.0, 0.17]; rpos = mid + [0.0, -0.22]
        else
            nrm = dot(nrm, mid) >= 0 ? nrm : -nrm
            jpos = mid + 0.36nrm; rpos = mid + 1.02nrm
        end
        jt = ax.text(jpos[1], jpos[2], "", ha="center", va="center", fontsize=j_fontsize, color=st.dot)
        ax.text(rpos[1], rpos[2], RXN_TEX[e.idx], ha="center", va="center", fontsize=rxn_fontsize, color=st.dot, linespacing=1.4)
        sc = ax.scatter(Float64[], Float64[], s=30, color=st.dot, edgecolors="white", linewidths=0.4, zorder=3)
        push!(items, (idx=e.idx, sgn=e.sgn, sc=sc, start=start, u=u, len=len, Ns=tr.N[e.idx], dt=tr.dt, jt=jt))
    end
    for (k, (x, y)) in NODE_XY
        box = CHEMOSTAT[k] ? "round,pad=0.42,rounding_size=0.15" : "circle,pad=0.32"
        ax.text(x, y, NODE_TXT[k], ha="center", va="center", fontsize=16, fontweight="bold", zorder=4,
                bbox=Dict("boxstyle" => box, "fc" => "white", "ec" => "black", "lw" => 1.5))
    end
    jb = ax.text(0.0, -1.58, "", ha="center", va="center", fontsize=j_fontsize + 1, color=tcolor)
    return items, jb
end

# Dot positions for every frame (precomputed so frames do not depend on drawing order)
function precompute_dots(items, times, ks; transit_frames=18)
    nfr = length(times)
    pos = [Vector{Matrix{Float64}}(undef, nfr) for _ in items]
    for (j, d) in enumerate(items)
        active = Tuple{Float64,Int}[]; hi = 0; lo = 0
        for f in 1:nfr
            N = d.sgn*net_at(d.Ns, d.dt, times[f]); k = ks[f]
            # launch a dot only when the net count reaches a new high (forward) or new low (backward),
            # so the back-and-forth jitter of near-equilibrium steps does not produce dot bursts
            nf = N - hi >= k ? fld(N - hi, k) : 0; hi += nf*k
            nb = lo - N >= k ? fld(lo - N, k) : 0; lo -= nb*k
            for _ in 1:nf
                push!(active, (f - rand(), 1))
            end
            for _ in 1:nb
                push!(active, (f - rand(), -1))
            end
            filter!(a -> (f - a[1]) <= transit_frames, active)
            P = zeros(length(active), 2)
            for (m, (f0, s)) in enumerate(active)
                frac = (f - f0)/transit_frames
                P[m, :] = d.start + (s > 0 ? frac : 1 - frac)*d.len*d.u
            end
            pos[j][f] = P
        end
    end
    return pos
end

function animate_stochastic(tr_nb, tr_br; t_rec=3000.0, t_lin=30.0, seconds=22, lin_seconds=8, fps=12,
                            JB_det=(1.391, 1.013), V=1.0, rxn_fontsize=19, j_fontsize=16, filename="braess_stochastic_flow.gif", dpi=75)
    set_style!(); Random.seed!(1)
    nfr = round(Int, seconds*fps); f_lin = round(Int, lin_seconds*fps)
    times = frame_times(t_rec, nfr, f_lin, t_lin)
    ks = [dot_k(f == 1 ? times[1] : times[f] - times[f-1]) for f in 1:nfr]

    fig = figure(figsize=(12, 8.6))
    ax1 = fig.add_axes([0.015, 0.37, 0.48, 0.56]); ax2 = fig.add_axes([0.505, 0.37, 0.48, 0.56])
    axp = fig.add_axes([0.085, 0.075, 0.885, 0.23])
    panels = [draw_network!(ax1, tr_nb, "No bridge", "#eef1fb", C_NB, false; rxn_fontsize=rxn_fontsize, j_fontsize=j_fontsize),
              draw_network!(ax2, tr_br, "With bridge", "#fcf0e7", C_BR, true; rxn_fontsize=rxn_fontsize, j_fontsize=j_fontsize)]
    dots = [precompute_dots(p[1], times, ks) for p in panels]
    clock = fig.text(0.5, 0.965, "", ha="center", va="center", fontsize=15)

    # running-average plot
    tg = exp.(range(0.0, log(t_rec), length=800))
    avgB(tr) = [(net_at(tr.N[5], tr.dt, t) + net_at(tr.N[8], tr.dt, t))/t for t in tg]
    yb = [avgB(tr_nb), avgB(tr_br)]
    axp.set_xscale("log"); axp.set_xlim(1, t_rec)
    late = vcat(yb[1][tg .>= 10], yb[2][tg .>= 10], collect(JB_det))
    axp.set_ylim(minimum(late) - 0.25, maximum(late) + 0.25)
    for (y, c) in zip(JB_det, (C_NB, C_BR))
        axp.axhline(y, color=c, lw=1.1, ls=(0, (4, 3)), alpha=0.75)
    end
    lines = [axp.plot(Float64[], Float64[], color=c, lw=2.2, label=l)[1]
             for (c, l) in ((C_NB, "No bridge"), (C_BR, "With bridge"))]
    heads = [axp.plot(Float64[], Float64[], "o", color=c, ms=6)[1] for c in (C_NB, C_BR)]
    tline = axp.axvline(1, color="0.6", lw=0.8)
    axp.set_xlabel(raw"time $t$", fontsize=14)
    axp.set_ylabel(raw"$\langle J_B \rangle$ (running avg.)", fontsize=14)
    axp.spines["top"].set_visible(false); axp.spines["right"].set_visible(false)
    axp.tick_params(labelsize=12)
    det = mpl_lines.Line2D([0], [0], color="0.4", lw=1.1, ls=(0, (4, 3)), label="deterministic (mass action)")
    axp.legend(handles=vcat(lines, [det]), loc="upper right", frameon=false, fontsize=12, ncol=3)

    function update(fr)
        f = fr + 1; t = max(times[f], 1e-9)
        clock.set_text(@sprintf("t = %.1f        1 dot = %d net event%s        V = %g", t, ks[f], ks[f] == 1 ? "" : "s", V))
        for (pi, (items, jb)) in enumerate(panels)
            NB = 0
            for (j, d) in enumerate(items)
                d.sc.set_offsets(size(dots[pi][j][f], 1) == 0 ? zeros(0, 2) : dots[pi][j][f])
                N = d.sgn*net_at(d.Ns, d.dt, t)
                d.jt.set_text(string(raw"$\langle J\rangle$ = ", @sprintf("%.2f", N/t)))
                d.idx in (5, 8) && (NB += N)
            end
            jb.set_text(string(raw"$\langle J_B\rangle$ = ", @sprintf("%.3f", NB/t)))
            m = tg .<= t
            lines[pi].set_data(tg[m], yb[pi][m])
            heads[pi].set_data(any(m) ? [tg[m][end]] : Float64[], any(m) ? [yb[pi][m][end]] : Float64[])
        end
        tline.set_xdata([max(t, 1.0), max(t, 1.0)])
        return nothing
    end
    update(nfr - 1)
    savefig(replace(filename, r"\.gif$" => "_last_frame.png"), dpi=dpi)
    anim = mpl_animation.FuncAnimation(fig, update, frames=nfr, interval=1000/fps, blit=false)
    anim.save(filename, writer=mpl_animation.PillowWriter(fps=fps), dpi=dpi)
    close(fig)
    return filename
end