using LinearAlgebra
using PyPlot

include("Braess_Paradox_functions.jl")

## REACTION LIST ##
## Buffered Step 1 (constant as a function of A): ##
# 1F) [X] + [A] -> X' + Z 
# 1R) X' + Z -> [X] + [A] 
# 2F) X' -> 0
# 2R) 0 -> X'
## Congested Step 1 (congests as A increases): ##
# 3F) [A] + E1 -> C1
# 3R) C1 -> E1 + [A]
# 4F) C1 -> E1 + Z'
# 4R) E1 + Z' -> C1
## Buffered Step 2 (constant as a function of A): ##
# 5F) Z' + [Y] -> Y' + [B]
# 5R) Y' + [B]  -> Z' + [Y]
# 6F) Y' -> 0 
# 6R) 0 -> Y'
## Congested Step 2 (congests as A increases): ##
# 7F) Z + E2 -> C2
# 7R) C2 -> E2 + Z
# 8F) C2 -> E2 + [B]
# 8R) E2 + [B] -> C2
## Interconversion of Z' and Z ("Extra" road in between that "should" increase the flux)
# 9F) Z -> Z'
# 9R) Z' -> Z


###### SET THE CHEMICAL POTENTIALS ######
V = 1.0 # Volume

## CHEMOSTATTED SPECIES ##
# Chemical Potentials
μA = 7.506 # Driving potential
μB = 0.0 # (ground)
μXYres = 0.0 # (ground) -> reservoirs for X and Y and degradation of Y' and X' (no additional driving added by these reactions, only buffering)
# Standard Chemical Potentials
μA_0 = 0.0 # X' (ground)
μB_0 = 0.0 # Y' (ground)
μXYres_0 = 0.0 # species X and Y (ground)

## FLUCTUATING SPECIES ##
# Standard Chemical Potentials
μXp_0 = 0.0 # X' (ground)
μYp_0 = 0.0 # Y' (ground)
μE1_0 = 0 # E1 (ground)
μE2_0 = 0 # E2 (ground)
μZ_0 = 0 # Z (ground)
μZp_0 = 0 # Z' (ground)

μC1_0 = -2.403392 # Enzyme complex 1: C1 
μC2_0 = -2.403392 # Enzyme complex 2: C2

###### SET THE FORWARD MASS ACTION REACTION RATES ######
## The reverse rates will be set by the LDB relations (ratios guaranteed by the chemical potentials) ##
k1 = 0.764808 # [X] + [A] <-> X' + Z 
k2 = 0.00538882 # X' <-> 0
k3 = 1 # [A] + E1 <-> C1
k4 = 0.143486 # C1 <-> E1 + Z'
k5 = 0.764808 # Z' + [Y] <-> Y' + [B]
k6 = 0.00538882 # Y' <-> 0
k7 = 1 # Z + E2 -> C2
k8 = 0.143486 # C2 <-> E2 + [B]
k9 = 0.0 # or 0 -> this is the bridge rate

###### SET THE STOCHASTIC RATE CONSTANTS ######
## Buffered Step 1 (constant as a function of A): ##
c1F = k1*V*exp(μA + μXYres - μA_0 - μXYres_0)  # 1F) [X] + [A] -> X' + Z 
c1R = k1*(1/V)*exp(μXp_0 + μZ_0 - μXYres_0 - μA_0) # 1R) X' + Z -> [X] + [A] 
c2F = k2 # 2F) X' -> 0
c2R = k2*V*exp(μXYres - μXYres_0 - μXp_0) # 2R) 0 -> X'
## Congested Step 1 (congests as A increases): ##
c3F = k3*exp(μA - μA_0) # 3F) [A] + E1 -> C1
c3R = k3*exp(μC1_0 - μE1_0 - μA_0) # 3R) C1 -> E1 + [A]
c4F = k4 # 4F) C1 -> E1 + Z'
c4R = k4*(1/V)*exp(μZp_0 + μE1_0 - μC1_0) # 4R) E1 + Z' -> C1
## Buffered Step 2 (constant as a function of A): ##
c5F = k5*exp(μXYres - μXYres_0) # 5F) Z' + [Y] -> Y' + [B]
c5R = k5*exp(μYp_0 + - μB - μB_0 - μXYres_0 - μZp_0) # 5R) Y' + [B]  -> Z' + [Y]
c6F = k6 # 6F) Y' -> 0 
c6R = k6*V*exp(μXYres - μXYres_0 - μYp_0) # 6R) 0 -> Y' 
## Congested Step 2 (congests as A increases): ##
c7F = k7*(1/V) # 7F) Z + E2 -> C2
c7R = k7*exp(μC2_0 - μE2_0 - μZ_0) # 7R) C2 -> E2 + Z
c8F = k8 # 8F) C2 -> E2 + [B]
c8R = k8*exp(μE2_0 + μB - μB_0 - μC2_0) # 8R) E2 + [B] -> C2
## Interconversion of Z' and Z ("Extra" road in between that "should" increase the flux)
c9F = k9  # 9F) Z -> Z'
c9R = k9*exp(μZp_0 - μZ_0) # 9R) Z' -> Z

rateVec = [c1F,c1R,c2F,c2R,c3F,c3R,c4F,c4R,c5F,c5R,c6F,c6R,c7F,c7R,c8F,c8R,c9F,c9R] # Create an array of the stochastic rates

###### CREATE THE INITIAL STATE VECTOR ######
# This keeps track of the number of each type of particle
Psi = [0,round(Int, 5.85918*V),0,0,0,round(Int, 5.85918*V),0,0] # Psi = [nX',nE1,nC1,nZ',nY',nE2,nC2,nZ]
Psi0 = zeros(length(Psi))
Psi0 .= Psi

###### SET THE SIMULATION PARAMETERS ######
MaxT = 1000 #Maximum time for the simulation. Increase this if you need to converge the calculations
t = 0.0 #Set the initial time to zero
Jsd = zeros(9) #The initial current from source to drain. We will update this as the simulation runs
addPsi = zeros(length(Psi)) #We're going to keep a running total of the number of particles weighted by the amount of time spent in that state, which will be normalized by the total time
cnt = 1

###### START THE SIMULATION ######
while t < MaxT
                global t,Psi,Jsd,addPsi,avgPsi,cnt 
                local dt 

                ## First, compute the propensity of all the reactions ##
                PropVec = ComputePropensities(Psi,rateVec)

                ## Compute the total "weight" of all the reactions (sum of the propensities)
                PropSum = sum(PropVec)

                ## Choose which reaction is taking place
                r = rand(); #find a random number between 0 and 1
                rxn = findfirst(r .< cumsum(PropVec[:]/PropSum)) #Create a vector where each reaction takes some interval between 0 and 1.
                                                                #The size of the interval corresponds to the "weight" or propensity of that reaction
                                                                #The random number will fall in the interval of one of the reactions, thereby selecting it
                Psi .= UpdateState(Psi,rxn) #Update the state vector based on the reaction that was chosen

                ## Choose the size of the timestep. This is based on a Poisson waiting time distribution.
                dt = log(1/rand(1)[1])/PropSum
                t += dt # Update the running timer

                ## Compute the source -> drain particle current based on the amount of time that passed and the reaction that took place
                Jsd = UpdateCurrent(Jsd,t,dt,rxn)
                addPsi += Psi*dt
                avgPsi = addPsi ./ t

                cnt += 1 #keep a running count of the number of Gillespie steps
                if mod(cnt,1000) == 0
                        #@show cnt, t
                end
end


println("Steady state current without the bridge is $(Jsd[5]+Jsd[8])")
println("Currents through the uncongested paths are $(Jsd[1]) and $(Jsd[5]). (Compare with $(Jsd[3]) and $(Jsd[8]))")
OgJsd = Jsd[5]+Jsd[8]

############################################################
############ RERUN WITH THE BRIDGE #########################
############################################################

###### UPDATE THE RATES ######
k9 = 100 # or 0 -> this is the bridge rate
## Interconversion of Z' and Z ("Extra" road in between that "should" increase the flux)
c9F = k9  # 9F) Z -> Z'
c9R = k9*exp(μZp_0 - μZ_0) # 9R) Z' -> Z

rateVec = [c1F,c1R,c2F,c2R,c3F,c3R,c4F,c4R,c5F,c5R,c6F,c6R,c7F,c7R,c8F,c8R,c9F,c9R]

###### CREATE THE INITIAL STATE VECTOR ######
# This keeps track of the number of each type of particle
Psi = [0,round(Int, 5.85918*V),0,0,0,round(Int, 5.85918*V),0,0] # Psi = [nX',nE1,nC1,nZ',nY',nE2,nC2,nZ]
Psi0 = zeros(length(Psi))
Psi0 .= Psi

###### SET THE SIMULATION PARAMETERS ######
t = 0.0 #Set the initial time to zero
Jsd = zeros(9) #The initial current from source to drain. We will update this as the simulation runs
addPsi = zeros(length(Psi)) #We're going to keep a running total of the number of particles weighted by the amount of time spent in that state, which will be normalized by the total time
cnt = 1

###### RUN THE SIMULATION AGAIN WITH THE BRIDGE ######
while t < MaxT
                global t,Psi,Jsd,addPsi,avgPsi,cnt 
                local dt 

                ## First, compute the propensity of all the reactions ##
                PropVec = ComputePropensities(Psi,rateVec)

                ## Compute the total "weight" of all the reactions (sum of the propensities)
                PropSum = sum(PropVec)

                ## Choose which reaction is taking place
                r = rand(); #find a random number between 0 and 1
                rxn = findfirst(r .< cumsum(PropVec[:]/PropSum)) #Create a vector where each reaction takes some interval between 0 and 1.
                                                                #The size of the interval corresponds to the "weight" or propensity of that reaction
                                                                #The random number will fall in the interval of one of the reactions, thereby selecting it
                Psi .= UpdateState(Psi,rxn) #Update the state vector based on the reaction that was chosen

                ## Choose the size of the timestep. This is based on a Poisson waiting time distribution.
                dt = log(1/rand(1)[1])/PropSum
                t += dt # Update the running timer

                ## Compute the source -> drain particle current based on the amount of time that passed and the reaction that took place
                Jsd = UpdateCurrent(Jsd,t,dt,rxn)
                addPsi += Psi*dt
                avgPsi = addPsi ./ t

                cnt += 1 #keep a running count of the number of Gillespie steps
                if mod(cnt,1000) == 0
                        #@show cnt, t
                end
end

println("Steady state current with the bridge is $(Jsd[5]+Jsd[8])")
println("Currents through the uncongested paths are $(Jsd[1]) and $(Jsd[5]). (Compare with $(Jsd[3]) and $(Jsd[8]))")
# 1 and 5 vs 3 and 8

NewJsd = Jsd[5]+Jsd[8]
println("Change in current upon adding the bridge is $(100*((NewJsd-OgJsd)/OgJsd))%")