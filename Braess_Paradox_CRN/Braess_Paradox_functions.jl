#############################################
## Compute the Propensity of Each Reaction ##
#############################################

function ComputePropensities(Psi,rateVec)
    # Compute the propensity of each function. This corresponds to the mass of probability flow for each reaction
    # Arguments
        # Psi -> State vector keeping track of the number of each particle type
        # rateVec -> Stochastic rates
    # Returns
        # PropVec -> Vector of the propensity for each of the eight reactions

        PropVec = zeros(18)
        # Psi = [nX',nE1,nC1,nZ',nY',nE2,nC2,nZ]
        ## REACTION LIST ##
        ## Buffered Step 1 (constant as a function of A): ##
        PropVec[1] = rateVec[1] # 1F) [X] + [A] -> X' + Z 
        PropVec[2] = rateVec[2]*Psi[1]*Psi[8] # 1R) X' + Z -> [X] + [A] 
        PropVec[3] = rateVec[3]*Psi[1] # 2F) X' -> 0
        PropVec[4] = rateVec[4] # 2R) 0 -> X'
        ## Congested Step 1 (congests as A increases): ##
        PropVec[5] = rateVec[5]*Psi[2] # 3F) [A] + E1 -> C1
        PropVec[6] = rateVec[6]*Psi[3] # 3R) C1 -> E1 + [A]
        PropVec[7] = rateVec[7]*Psi[3] # 4F) C1 -> E1 + Z'
        PropVec[8] = rateVec[8]*Psi[2]*Psi[4] # 4R) E1 + Z' -> C1
        ## Buffered Step 2 (constant as a function of A): ##
        PropVec[9] = rateVec[9]*Psi[4] # 5F) Z' + [Y] -> Y' + [B]
        PropVec[10] = rateVec[10]*Psi[5] # 5R) Y' + [B]  -> Z' + [Y]
        PropVec[11] = rateVec[11]*Psi[5] # 6F) Y' -> 0 
        PropVec[12] = rateVec[12] # 6R) 0 -> Y'
        ## Congested Step 2 (congests as A increases): ##
        PropVec[13] = rateVec[13]*Psi[8]*Psi[6] # 7F) Z + E2 -> C2
        PropVec[14] = rateVec[14]*Psi[7] # 7R) C2 -> E2 + Z
        PropVec[15] = rateVec[15]*Psi[7] # 8F) C2 -> E2 + [B]
        PropVec[16] = rateVec[16]*Psi[6] # 8R) E2 + [B] -> C2
        ## Interconversion of Z' and Z ("Extra" road in between that "should" increase the flux)
        PropVec[17] = rateVec[17]*Psi[8] # 9F) Z -> Z'
        PropVec[18] = rateVec[18]*Psi[4] # 9R) Z' -> Z 

        return PropVec
end

###########################################
## Update the State to Your State Vector ##
###########################################

function UpdateState(Psi,rxn)
    # Update the state (number of each species type) based on the reaction that just occured
    # Arguments
        # Psi -> State vector keeping track of the number of each particle type
        # rxn -> the reaction 1->8 that just occurred
    # Returns
        # PsiNew -> The updated state vector

        # Psi = [nX',nE1,nC1,nZ',nY',nE2,nC2,nZ] x 18 reactions
        StoichMatrix = zeros(8,18) #Matrix encoding the change to each of the 4 species [nI,nE,nIE,nI2E] as a consequence of each of the 8 reactions
        ## Buffered Step 1 (constant as a function of A): ##
        StoichMatrix[:,1] = [1,0,0,0,0,0,0,1] # 1F) [X] + [A] -> X' + Z 
        StoichMatrix[:,2] = [-1,0,0,0,0,0,0,-1] # 1R) X' + Z -> [X] + [A] 
        StoichMatrix[:,3] = [-1,0,0,0,0,0,0,0] # 2F) X' -> 0
        StoichMatrix[:,4] = [1,0,0,0,0,0,0,0] # 2R) 0 -> X'
        ## Congested Step 1 (congests as A increases): ##
        StoichMatrix[:,5] = [0,-1,1,0,0,0,0,0] # 3F) [A] + E1 -> C1
        StoichMatrix[:,6] = [0,1,-1,0,0,0,0,0] # 3R) C1 -> E1 + [A]
        StoichMatrix[:,7] = [0,1,-1,1,0,0,0,0] # 4F) C1 -> E1 + Z'
        StoichMatrix[:,8] = [0,-1,1,-1,0,0,0,0] # 4R) E1 + Z' -> C1
        ## Buffered Step 2 (constant as a function of A): ##
        StoichMatrix[:,9] = [0,0,0,-1,1,0,0,0] # 5F) Z' + [Y] -> Y' + [B]
        StoichMatrix[:,10] = [0,0,0,1,-1,0,0,0] # 5R) Y' + [B]  -> Z' + [Y]
        StoichMatrix[:,11] = [0,0,0,0,-1,0,0,0] # 6F) Y' -> 0 
        StoichMatrix[:,12] = [0,0,0,0,1,0,0,0] # 6R) 0 -> Y'
        ## Congested Step 2 (congests as A increases): ##
        StoichMatrix[:,13] = [0,0,0,0,0,-1,1,-1] # 7F) Z + E2 -> C2
        StoichMatrix[:,14] = [0,0,0,0,0,1,-1,1] # 7R) C2 -> E2 + Z
        StoichMatrix[:,15] = [0,0,0,0,0,1,-1,0] # 8F) C2 -> E2 + [B]
        StoichMatrix[:,16] = [0,0,0,0,0,-1,1,0] # 8R) E2 + [B] -> C2
        ## Interconversion of Z' and Z ("Extra" road in between that "should" increase the flux)
        StoichMatrix[:,17] = [0,0,0,1,0,0,0,-1] # 9F) Z -> Z'
        StoichMatrix[:,18] = [0,0,0,-1,0,0,0,1] # 9R) Z' -> Z


        # Update your state vector
        PsiNew = Psi .+  StoichMatrix[:,rxn]
        return PsiNew
end

#####################################################
## Update the Value of the Source -> Drain Current ##
#####################################################

function UpdateCurrent(Jsd,t,dt,rxn)
    # Update the source->drain current based on the reaction that just occured
    # Arguments
        # Jsd -> An array of currents for reations 1->9
        # rxn -> the reaction 1->18 that just occurred (even -> reverse rate)
        # t -> the total time that has run
        # dt -> the timestep that was taken
    # Returns
        # JsdNew -> The updated S->D current
        
    JsdNew = Jsd .* ((t - dt)/t)
    JsdNew[cld(rxn,2)] += (iseven(rxn) ? -1 : 1)/t
    return JsdNew
end