import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from NumSimu2H import Simu
from Distrib import PQLf
from scipy.signal import find_peaks
plt.rcParams.update({'font.size': 18, 'text.usetex' : True})
FT = 18

## Parameters
theta = -5 # Decision threshold (<0)
alpha = 1#1.1 # Foraging cost (>0)
B = 0.05
p0 = 0.6
p1 = 0.8
beta = 1; z0 = 0; z1 = 0; xF0 = 0; xF1 = 0

dep = 0 #0: non-depleting, 1: depleting
Am = 200
iDeltar = 1

NL = 2500 # L group size
NF = 0 # F group size
co = 3 # 0 no coupling, 1/2 reward coupling only, 1 diff coupling, 2 pulsatile, 3 counting
no = 0
kr = 0; kdiff = 0; kd = 0; ka = 0; kc = 0; eta = 1/2 # Coupling parameters
Ttr = 2 # Travel tine
D = 0.1 # Delay coupling
e = 1 # Time step to compute P 
Lf = 100 # Duration at the end of the simulation to compute the equilibrium metrics by averaging

tf = 300 # Duration of the simulation
dt = 0.02 # Time step
Deltar = iDeltar*dt
Lt = np.arange(1e-10,tf,dt) # List of times
nsimu = 1 # number of simulations

# Numerical simulation 
[LTb,LTbF,LT0L,LT1L,Lpatch0L,Lpatch1L,LT0F,LT1F,LTeq,Lpatch0F,Lpatch1F,Tm1,LTex,Lrw,LX] = Simu(B,alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu)
        
print('simu done')  

T0 = LTex

####################
# Figures 

plt.figure(figsize=(3.5,2))
plt.plot(Lt,LX,color='C0')
plt.axvspan(0,T0[0], alpha=0.2, color='blue',label=r'Patch 0')
for l in range(len(T0)-1):
        if l%2==0:
	        if l==0:
		        plt.axvspan(T0[l]+Ttr,T0[l+1], alpha=0.2, color='red',label=r'Patch 1')
	        else:
		        plt.axvspan(T0[l]+Ttr,T0[l+1], alpha=0.2, color='red')
        else:
	        plt.axvspan(T0[l]+Ttr,T0[l+1], alpha=0.2, color='blue')
plt.axvspan(T0[-1]+Ttr,Lt[-1], alpha=1, color='white',ec='black',label=r'Travel time')
plt.xlim(0,250)
plt.axhline(theta,linestyle='--',color='k',label=r'$\theta$')
plt.legend(loc='center left',fontsize=18,bbox_to_anchor=(1,0.5))
plt.ylabel(r'$x$')
plt.xlabel(r'$t (s)$')
plt.savefig('./figures/ExampleX.pdf',bbox_inches='tight')
#############################################

 
dT = 0.1; T = np.arange(1e-10,tf+400,dT); nf = 12
end = np.argwhere(np.abs(T-tf)==np.min(np.abs(T-tf)))[0][0]
[P0L,P1L,Q0L,Q1L] = PQLf(theta,B,alpha,p0,p1,nf,Ttr,T,dT) 

peaksh, _ = find_peaks(Q1L, height=0)  
peaksm, _ = find_peaks(1-Q1L, height=0)  
peaks = np.sort(np.concatenate([peaksh,peaksm]))
print('peaks',T[peaks])

end = np.argwhere(np.abs(T-tf)==np.min(np.abs(T-tf)))[0][0]
print(end)
print(end,np.sum(T[0:end]))
eps = 6

# Equilibrium metrics
a0L = alpha-p0; a1L = alpha - p1
Qeq0L = 1/(-2*a0L*Ttr/theta+1+a0L/a1L)
T0L = -theta/a0L
Qeq1L = 1/(-2*a1L*Ttr/theta+1+a1L/a0L)
T1L = -theta/a1L
Peq0L = Qeq0L/T0L; Peq1L = Qeq1L/T1L
a0F= alpha-p0 - kc*(Qeq0L-eta)
a1F= alpha-p1 - kc*(Qeq1L-eta)
Qeq0F = 1/(-2*a0F*Ttr/theta +1+a0F/a1F)
T0F = -theta/a0F
Qeq1F = 1/(-2*a1F*Ttr/theta +1+a1F/a0F)
T1F = -theta/a1F
Peq0F = Qeq0F/T0F
Peq1F = Qeq1F/T1F


### Leading
############################################################################################
nb = tf # bins number
fig, ax = plt.subplots(nrows=1,ncols=2,figsize=(7.5,3))

T[peaks]

LTbm = np.sum(LTb,axis=0)/(NL*nsimu*e)
LTbs = np.std(LTb/(NL*e),axis=0)
ax[0].plot(np.arange(0,tf,e),LTbm,label='Simulations')
ax[0].fill_between(np.arange(0,tf,e),LTbm-LTbs,LTbm+LTbs, alpha=0.1, color='b',label='SD')
ax[0].axhline(Peq1L,linestyle='--',color='k',label=r'$P^1_{\mathrm{eq}}$')
ax[0].plot(T,P1L,label=r'$P^1$',color='orange') #,linestyle=(0, (5, 1))
for n in range(1,8):
        if n==1:
                ax[0].axvline((-theta/a0L-theta/a1L)*n,linestyle='--',color='gray',alpha=0.7,label=r'$T_\nu^1$')
        else:
                ax[0].axvline((-theta/a0L-theta/a1L)*n,linestyle='--',color='gray',alpha=0.7)
                
                
        
ax[0].set_xlabel(r'$t~(s)$')
ax[0].set_ylabel(r'$P^1$')
handles, labels = ax[0].get_legend_handles_labels()
order = [3,0,1,2]
#ax[0].legend([handles[idx] for idx in order],[labels[idx] for idx in order],loc='upper right',fontsize=13) 
#ax[0].legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=13)
ax[0].set_xlim(0,250)

FT2 = 10
Lpatchm = np.sum(Lpatch1L,axis=0)/(NL*nsimu)
Lpatchs = np.std(Lpatch1L/NL,axis=0)
ax[1].plot(Lt,Lpatchm)
ax[1].fill_between(Lt,Lpatchm-Lpatchs,Lpatchm+Lpatchs, alpha=0.1, color='b')
ax[1].plot(T,Q1L,color='orange',label=r'$Q^1$')
ax[1].axhline(Qeq1L,linestyle='--',color='k',label=r'$Q_{\mathrm{eq}}^1$')
for n in range(1,8):
        ax[1].axvline((-theta/a0L-theta/a1L)*n,linestyle='--',color='gray',alpha=0.7)
###
idx = peaks[0:eps]
for i in range(len(idx)):
        if i==0:
                ax[1].plot([T[idx[i]],T[idx[i]]],[Qeq1L,Q1L[idx[i]]],'o-',color='tab:red',label=r'$\mathcal{C}_\nu^1$')
        else:
                ax[1].plot([T[idx[i]],T[idx[i]]],[Qeq1L,Q1L[idx[i]]],'o-',color='tab:red')
                              
###
ax[1].set_xlabel(r'$t~(s)$')
ax[1].set_ylabel(r'$Q^1$')
ax[1].set_ylim(-0.05,1.05)
#ax[1].legend(loc='center left',bbox_to_anchor=(1,0.5),fontsize=13)
ax[1].set_xlim(0,250)
fig.tight_layout()
fig.savefig('./figures/PQL1.pdf',bbox_inches='tight')
plt.show()





