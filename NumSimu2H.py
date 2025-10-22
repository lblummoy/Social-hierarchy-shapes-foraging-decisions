import numpy as np
import matplotlib.pyplot as plt
def Simu(BL,alpha,theta,B,p0L,p1L,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,b0,b1,kdiff,kd,ka,kp,eta,e,Lf,Lt,dt,nsimu):
        N = NL+NF
        p0F = p0L*beta; p1F = p1L*beta # F reward probabilities
        iD = int(D/dt) # Coupling delay
        VecF = np.zeros(N); VecF[NL:] = np.ones(N-NL)
        sqrt_bis = np.sqrt(2*B*dt)
        LT0L = []; LT0F = [] # Record departure times of patch 0 for all simulations
        LT1L = []; LT1F = [] # Record departure times of patch 1 for all simulations
        LTeq = np.zeros(nsimu); Tm1 = np.zeros(nsimu);Tm2 = np.zeros(nsimu);Tm3 = np.zeros(nsimu);Tm4 = np.zeros(nsimu)
        if N>=4:
                Nplot=4
        else:
	        Nplot=N
        LX = np.zeros(len(Lt)) # Record X for one sample
        Lrw = np.zeros(len(Lt)) # Record X for one sample
        LXF = np.zeros(len(Lt))
        Lpatch0L = np.zeros(len(Lt)); Lpatch1F = np.zeros((nsimu,len(Lt)))
        Lpatch0F = np.zeros(len(Lt)); Lpatch1L = np.zeros((nsimu,len(Lt))); LTb = np.zeros((nsimu,int((Lt[-1]+dt)/e)))
        LTbF = np.zeros((nsimu,int((Lt[-1]+dt)/e)))
        Lt_1 = [];Lt_2 = [];Lt_3 = [];Lt_4 = [];
        
        LTex = []
        for ns in range(nsimu):
                print(ns)
                X = np.zeros(N) # Initial decision variable
                patch = np.zeros(N) # Initial patch
                patchR0 = np.zeros(N); patchR1 = np.zeros(N)
                p = (p1L*np.heaviside(patch-0.5,0) + p0L*np.heaviside(0.5-patch,0))*(1-VecF)
                p+= (p1F*np.heaviside(patch-0.5,0) + p0F*np.heaviside(0.5-patch,0))*VecF
                pl = (p1L*b1*np.heaviside(patch-0.5,0) + p0L*b0*np.heaviside(0.5-patch,0))*(1-VecF)
                LTlast = -Ttr*np.ones(N) # Record last departure time for each agent
                D0 = 0; D1 = 0; D0d = 0; D1d = 0; D1cum=0; LTbp = []; 
                D1cumF=0; LTbFp = []
                nd0 = 0; nd1 = 0;
                nin1 = np.zeros(NF); nin2 = np.zeros(NF); nin3 = np.zeros(NF); nin4 = np.zeros(NF) 
                ref = np.ones(N)
                Lpatch0pL = []; Lpatch1pL = []; Lpatch0pF = []; Lpatch1pF = []
                LTsF = []
                Crw = np.zeros(N)
                change = np.zeros(N)
                CL = np.zeros((N,iD))
                for it in range(len(Lt)):
                        t = Lt[it] # Time
                        
                        # Food rewards
                        pr = np.random.rand(N)
                        rw = np.heaviside(p-pr,1)*ref
                        rwl = np.heaviside(pl-pr,1)*ref
                        if dep==1 and it%iDeltar==0:
                                p0L = p0L-rw/Am
                                p1L = p1L-rw/Am
                                p0F = p0L*apL; p1F = p1L*apL

                        # Reward coupling
                        if co>0:
                                # XL
                                X[0:NL] = (X[0:NL] + dt*(rw[0:NL] - alpha) + sqrt_bis*np.random.randn(NL))*ref[0:NL] #
                                change[0:NL] = np.heaviside(theta-X[0:NL],0) # If a threshold is reached, the agent change for the next patch                           
                                if ns==0:
                                        LX[it] = X[0]
                                
                                patchR0[0:NL] = patch[0:NL]*np.floor(patch[0:NL]==1) + (patchR0[0:NL] + (patch[0:NL]-patchR0[0:NL])*ref[0:NL])*np.floor(patch[0:NL]==0)
                                patchR1[0:NL] = patch[0:NL]*np.floor(patch[0:NL]==0) + (patchR1[0:NL] + (patch[0:NL]-patchR1[0:NL])*ref[0:NL])*np.floor(patch[0:NL]==1)
                                Lpatch0pL.append(np.sum(patchR0[0:NL]))
                                Lpatch1pL.append(np.sum(patchR1[0:NL]))
                                
                                
                                
                                #If departure
                                
                                D0 = 0; D1 = 0; D0d = 0; D1d = 0
                                if (X[0:NL]<=theta).any():
                                        LTlast[0:NL] = LTlast[0:NL]*(1-change[0:NL]) + t*change[0:NL] # Update the vector of last departure times
                                        for i in range(NL):
                                                if change[i]>0:  
                                                        if patch[i]==0:
	                                                        D0+=1
	                                                        LT0L.append(t)
                                                        if patch[i]==1:
	                                                        D1+=1
	                                                        D1cum+=1
	                                                        LT1L.append(t)
                                                        if ns==0 and i==0:
                                                                LTex.append(t)
                                                        nd0 = np.sum(1-patchR0[0:NL])
                                                        nd1 = np.sum(patchR1[0:NL])

                                        patch[0:NL] = patch[0:NL] + (-np.floor(patch[0:NL]==1)+np.floor(patch[0:NL]==0))*change[0:NL]
                                        p[0:NL] = (p1L*np.heaviside(patch[0:NL]-0.5,0) + p0L*np.heaviside(0.5-patch[0:NL],0))
                                        X[0:NL] = X[0:NL]*(1-change[0:NL])*ref[0:NL]
                                if it%int(e/dt)==0:
                                        LTbp.append(D1cum)
                                        D1cum = 0

                                
                                
                                # Travel time
                                ref[0:NL] = np.heaviside(t-LTlast[0:NL]-Ttr,1) # Update refractory variable, =0 during traveling periods, 1 otherwise

                                
                                if co==0.5: # reward coupling
                                        Crw0 = np.sum(rwl[0:NL]*(1-patch[0:NL])*ref[0:NL])
                                        Crw1 = np.sum(rwl[0:NL]*patch[0:NL]*ref[0:NL])
                                        if no==0:
                                                Crw0 = Crw0/NL
                                                Crw1 = Crw1/NL
                                        elif no==1:
                                                if np.sum((1-patch[0:NL])*ref[0:NL])>0:
                                                        Crw0 = Crw0/(np.sum((1-patch[0:NL])*ref[0:NL]))
                                        
                                                if np.sum(patch[0:NL]*ref[0:NL])>0:
                                                        Crw1 = Crw1/(np.sum(patch[0:NL]*ref[0:NL]))
                                        CL[:,it%iD] = kr*(Crw0*(1-patch) + Crw1*patch)

                                # Belief coupling
                                
                                # co=0: No coupling
                                elif co==1: # Diffusive coupling
                                        clp0 = 0; clp1 = 0
                                        clp = 0
                                        b = b0*(1-patch) + b1*patch
                                        
                                        clp0 = np.sum((X*b*(1-patch)*ref)[0:NL])
                                        clp1 = np.sum((X*b*patch*ref)[0:NL])

                                        if no==0:
                                                clp0 = clp0*kdiff/NL; clp1 = clp1*kdiff/NL
                                        elif no==1:
                                                if np.sum((1-patch[0:NL])*ref[0:NL])>0:
                                                        clp0 = clp0/(np.sum((1-patch[0:NL])*ref[0:NL]))
                                                if np.sum(patch[0:NL]*ref[0:NL])>0:
                                                        clp1 = clp1/(np.sum(patch[0:NL]*ref[0:NL]))
                                        clp = clp0*(1-patch) + clp1*patch
                                        

                                        CL[:,it%iD] = clp
                                elif co==2: 
                                        if no==0: # Pulsatile coupling /NL
                                                D0d = D0/(NL*dt); D1d = D1/(NL*dt)
                                        elif no==1: # Pulsatile coupling /nL
                                                if nd0>0:
                                                        D0d = D0/nd0/dt
                                                if nd1>0:
                                                        D1d = D1/nd1/dt
                                        Dd = D0d*(1-patch) + D1d*patch
                                        Da = D1d*(1-patch) + D0d*patch
                                        CL[:,it%iD] =  - kd*Dd + ka*Da


                                elif co==3: # Counting coupling 
                                        CL[:,it%iD] = kp*((np.sum((1-patch[0:NL])*ref[0:NL])/NL-eta)*(1-patch) + (np.sum(patch[0:NL]*ref[0:NL])/NL-eta)*patch)
                                
                                # XF	
                                X[NL:] = (X[NL:] + dt*(rw[NL:] - alpha + VecF[NL:]*CL[NL:,-1]) + sqrt_bis*np.random.randn(N-NL))*ref[NL:]

                        else: #No coupling
                                X = (X + dt*(rw - alpha) + sqrt_bis*np.random.randn(N))*ref


                                
                        change[NL:] = np.heaviside(theta-X[NL:],0) # If a threshold is reached, the agent change for the next patch

                        if ns==0:
                                LXF[it] = np.sum(X*patch*VecF)/(N-NL)

                        patchR0[NL:] = patch[NL:]*np.floor(patch[NL:]==1) + (patchR0[NL:] + (patch[NL:]-patchR0[NL:])*ref[NL:])*np.floor(patch[NL:]==0)
                        patchR1[NL:] = patch[NL:]*np.floor(patch[NL:]==0) + (patchR1[NL:] + (patch[NL:]-patchR1[NL:])*ref[NL:])*np.floor(patch[NL:]==1)
                        Lpatch0pF.append(np.sum(patchR0[NL:]))
                        Lpatch1pF.append(np.sum(patchR1[NL:]))

                        #If departure
                        if (X[NL:]<=theta).any():
                                
                                for i in np.arange(NL,N,1):
                                        if change[i]>0:
	                                        
	                                        if patch[i]==0:
		                                        LT0F.append(t)
	                                        if patch[i]==1:
		                                        LT1F.append(t)
		                                        D1cumF+=1
		                                        if t>Lt[-1]-Lf:
		                                                LTsF.append(t-LTlast[i]-Ttr)
		                                        if nin1[i-NL]==0:
		                                                Lt_1.append(t)
		                                                nin1[i-NL]+=1
		                                        
		                                                
                                        
                                LTlast[NL:] = LTlast[NL:]*(1-change[NL:]) + t*change[NL:] # Update the vector of last departure times
                                patch[NL:] = patch[NL:] + (-np.floor(patch[NL:]==1)+np.floor(patch[NL:]==0))*change[NL:]
                                p[NL:]= (p1F*np.heaviside(patch[NL:]-0.5,0) + p0F*np.heaviside(0.5-patch[NL:],0))#*VecF
                                pl = (p1L*b1*np.heaviside(patch-0.5,0) + p0L*b0*np.heaviside(0.5-patch,0))*(1-VecF)
                                X[NL:] = X[NL:]*(1-change[NL:])*ref[NL:]
                        if it%int(e/dt)==0:
                                LTbFp.append(D1cumF)
                   
                                D1cumF = 0
                        # Traveling time
                        ref[NL:] = np.heaviside(t-LTlast[NL:]-Ttr,1) # Update refractory variable, =0 during traveling periods, 1 otherwise


                LTeq[ns] = np.mean(LTsF)
                Tm1[ns] = np.mean(Lt_1)	
                if co>0:
                        Lpatch0L = Lpatch0L + np.array(Lpatch0pL)
                        Lpatch1L[ns,:] = np.array(Lpatch1pL)	
                        LTb[ns,:] = np.array(LTbp)
                Lpatch1F[ns,:] = np.array(Lpatch1pF)
                Lpatch0F = Lpatch0F + np.array(Lpatch0pF)	


                LTbF[ns,:] = np.array(LTbFp)
        
	
	
        return [LTb,LTbF,LT0L,LT1L,Lpatch0L,Lpatch1L,LT0F,LT1F,LTeq,Lpatch0F,Lpatch1F,Tm1,LTex,Lrw,LX]
            




