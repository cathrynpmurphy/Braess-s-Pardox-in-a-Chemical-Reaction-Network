###########################################################################
## Deterministic mass-action model of the Braess-paradox reaction network
## (same reactions, species order and potentials as the Gillespie script)
##
## Concentrations are dimensionless (relative to a standard concentration 1).
## Forward rate constants are set by hand; every reverse rate constant is set by
## local detailed balance (LDB):  k_rev = k_fwd * exp(sum mu0_products - sum mu0_reactants)
## Chemostatted species ([A], [B], reservoirs) enter as activities exp(mu - mu0).
###########################################################################
using LinearAlgebra
using Printf

## REACTION LIST ## (net flux J[r] = forward - reverse)
## Buffered Step 1:   1) [X] + [A] <-> X' + Z        2) X' <-> 0 (reservoir)
## Congested Step 1:  3) [A] + E1 <-> C1             4) C1 <-> E1 + Z'
## Buffered Step 2:   5) Z' + [Y] <-> Y' + [B]       6) Y' <-> 0 (reservoir)
## Congested Step 2:  7) Z + E2 <-> C2               8) C2 <-> E2 + [B]
## Bridge:            9) Z <-> Z'

###### CHEMICAL POTENTIALS (units of RT) ######
## Chemostatted species
μA     = 7.506      # driving potential  ([A] = exp(7.506) ≈ 1819.5)
μB     = 0.0        # ground
μXYres = 0.0        # reservoirs for X, Y and for X', Y' exchange (no extra drive)
μA_0 = 0.0; μB_0 = 0.0; μXYres_0 = 0.0
## Fluctuating species (standard potentials)
μXp_0 = 0.0; μYp_0 = 0.0
μE1_0 = 0.0; μE2_0 = 0.0
μZ_0  = 0.0; μZp_0 = 0.0
μC1_0 = -2.403392   # = -ln(k_on/k_off) = -ln(1/0.0904107)
μC2_0 = -2.403392

###### FORWARD MASS-ACTION RATE CONSTANTS ######
k1 = 0.764808       # [X] + [A] -> X' + Z
k2 = 0.00538882     # X' -> 0
k3 = 1.0            # [A] + E1 -> C1
k4 = 0.143486       # C1 -> E1 + Z'
k5 = 0.764808       # Z' + [Y] -> Y' + [B]
k6 = 0.00538882     # Y' -> 0
k7 = 1.0            # Z + E2 -> C2
k8 = 0.143486       # C2 -> E2 + [B]

###### CONSERVED ENZYME TOTALS ######
ET1 = 5.85918       # [E1] + [C1]
ET2 = 5.85918       # [E2] + [C2]

###### RATE CONSTANTS (forward and LDB reverse) ######
function rate_constants(k9)
    aA = exp(μA - μA_0); aB = exp(μB - μB_0); aR = exp(μXYres - μXYres_0)
    return (
        k1F = k1*aA*aR,                                     # constant (zeroth order in free species)
        k1R = k1*exp(μXp_0 + μZ_0 - μXYres_0 - μA_0),       # × [X'][Z]
        k2F = k2,                                           # × [X']
        k2R = k2*exp(μXYres - μXp_0),                       # constant inflow from reservoir
        k3F = k3*aA,                                        # × [E1]
        k3R = k3*exp(μC1_0 - μE1_0 - μA_0),                 # × [C1]
        k4F = k4,                                           # × [C1]
        k4R = k4*exp(μE1_0 + μZp_0 - μC1_0),                # × [E1][Z']
        k5F = k5*aR,                                        # × [Z']
        k5R = k5*aB*exp(μYp_0 + μB_0 - μXYres_0 - μZp_0),   # × [Y']
        k6F = k6,                                           # × [Y']
        k6R = k6*exp(μXYres - μYp_0),                       # constant inflow from reservoir
        k7F = k7,                                           # × [Z][E2]
        k7R = k7*exp(μC2_0 - μE2_0 - μZ_0),                 # × [C2]
        k8F = k8,                                           # × [C2]
        k8R = k8*aB*exp(μE2_0 + μB_0 - μC2_0),              # × [E2]
        k9F = k9,                                           # × [Z]   (Z -> Z')
        k9R = k9*exp(μZp_0 - μZ_0),                         # × [Z']  (Z' -> Z)
    )
end

###### NET FLUXES ######
# c = [X', E1, C1, Z', Y', E2, C2, Z]   (same order as Psi in the Gillespie script)
function net_fluxes(c, kr)
    nXp, nE1, nC1, nZp, nYp, nE2, nC2, nZ = c
    return [kr.k1F       - kr.k1R*nXp*nZ,
            kr.k2F*nXp   - kr.k2R,
            kr.k3F*nE1   - kr.k3R*nC1,
            kr.k4F*nC1   - kr.k4R*nE1*nZp,
            kr.k5F*nZp   - kr.k5R*nYp,
            kr.k6F*nYp   - kr.k6R,
            kr.k7F*nZ*nE2 - kr.k7R*nC2,
            kr.k8F*nC2   - kr.k8R*nE2,
            kr.k9F*nZ    - kr.k9R*nZp]
end

###### STOICHIOMETRY (rows: species, columns: net reactions 1-9) ######
const S = [ 1 -1  0  0  0  0  0  0  0;   # X'
            0  0 -1  1  0  0  0  0  0;   # E1
            0  0  1 -1  0  0  0  0  0;   # C1
            0  0  0  1 -1  0  0  0  1;   # Z'
            0  0  0  0  1 -1  0  0  0;   # Y'
            0  0  0  0  0  0 -1  1  0;   # E2
            0  0  0  0  0  0  1 -1  0;   # C2
            1  0  0  0  0  0 -1  0 -1 ]  # Z

rhs(c, kr) = S*net_fluxes(c, kr)     # dc/dt

###### STEADY STATE: pseudo-transient continuation ######
# Backward-Euler steps with a growing time step: stable for this stiff system,
# keeps E1+C1 and E2+C2 exactly conserved, and becomes Newton's method at the end.
function jacobian_fd(f, c)
    n = length(c); f0 = f(c); Jm = zeros(n, n)
    for j in 1:n
        h = 1e-7*max(abs(c[j]), 1.0)
        cp = copy(c); cp[j] += h
        Jm[:, j] = (f(cp) - f0)/h
    end
    return Jm
end

function steady_state(kr, c0; dt0=1e-3, tol=1e-9, maxit=5000)
    f = x -> rhs(x, kr)
    c = float.(copy(c0)); dt = dt0
    for it in 1:maxit
        F = f(c)
        norm(F, Inf) < tol && return c
        Δ = (I/dt - jacobian_fd(f, c)) \ F
        cnew = c + Δ
        if any(cnew .< 0)          # step overshot: shrink it and retry
            dt /= 4
            continue
        end
        c = cnew
        dt = min(2dt, 1e14)
    end
    error("steady state not reached")
end

###### RUN: without and with the bridge ######
c0 = [0.0, ET1, 0.0, 0.0, 0.0, ET2, 0.0, 0.0]   # all enzyme free at t = 0
names = ["no bridge (k9 = 0)", "bridge (k9 = 100)"]
JB = zeros(2)
for (i, k9) in enumerate((0.0, 100.0))
    kr = rate_constants(k9)
    c  = steady_state(kr, c0)
    J  = net_fluxes(c, kr)
    JB[i] = J[5] + J[8]                  # net production of B
    @printf("%s\n", names[i])
    @printf("  J_B = %.4f | A->Z (1) = %.4f  A->Z' (4) = %.4f  bridge Z'->Z = %.4f  Z->B (8) = %.4f  Z'->B (5) = %.4f\n",
            JB[i], J[1], J[4], -J[9], J[8], J[5])
    @printf("  [X'] = %.2f  [Y'] = %.2f  [Z] = %.3f  [Z'] = %.3f  E1 bound = %.4f  E2 bound = %.4f\n",
            c[1], c[5], c[8], c[4], c[3]/ET1, c[7]/ET2)
end
@printf("Change in B output with bridge: %.2f %%\n", 100*(JB[2]/JB[1] - 1))