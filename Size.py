import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from scipy.signal import find_peaks
from Distrib import PQFfm, alm
plt.rcParams.update({'font.size': 13, 'text.usetex' : True})

## Parameters
co = 3 # 2 pulsatile 1, 2.5: pulsatile 2
no = 1
theta = -5 # Decision threshold (<0)
alpha = 1 # Foraging cost
B = 0.05 # Noise parameter (>0)
p0in = 0.6 # Probability to get a piece of food (0 to 1)
p1in = 0.9
beta = 0.3 # Reduced reward probability factor
# Coupling parameters
kr = 0; kd = 0; ka = 0; thb = 0; z0 = 0; z1 = 0; kdiff = 0; xF0 = 0; xF1 = 0
Ttr = 0.5 # Travel time
D = 0.1 # Coupling delay
dT = 0.1 # Time step
T = np.arange(1e-10,400,dT) # List of times 
nf = 12 #Number of oscillations
eps = 6 # Number of extrema used to estimate cohesion

# Analytical solution
p0 = p0in
p1 = p1in
# Equilibrium metrics
a0L = alpha-p0; a1L = alpha - p1
Qeq0L = 1/(-2*a0L*Ttr/theta+1+a0L/a1L)
T0L = -theta/a0L
Qeq1L = 1/(-2*a1L*Ttr/theta+1+a1L/a0L)
T1L = -theta/a1L
Peq0L = Qeq0L/T0L
Peq1L = Qeq1L/T1L

kc = 0.2; eta = 0.25 # Counting coupling parameters

# Equilibrium metrics
a0F= alpha-p0*beta - kc*(Qeq0L-eta)
a1F= alpha-p1*beta - kc*(Qeq1L-eta)
Qeq0F = 1/(-2*a0F*Ttr/theta +1+a0F/a1F)
T0F = -theta/a0F
Qeq1F = 1/(-2*a1F*Ttr/theta +1+a1F/a0F)
T1F = -theta/a1F
Peq0F = Qeq0F/T0F
Peq1F = Qeq1F/T1F


MP1 = Peq1F 
MQ1= Qeq1F  
MT1 = T1F
if a0F<=0 or a1F<=0:
        print(kc,'NEGATIVE')
        MP1 = -1 
        MQ1= -1  
        MT1= -1
print('a',a0F,a1F)

# Analytical distributions
[alphaF0,alphaF1,alphaF0i] = alm(co,no,theta,B,alpha,p0,p1,nf,Ttr,D,kr,z0,z1,kc,eta,kd,ka,kdiff,xF0,xF1,T,dT,eps)
[P0F,P1F,Q0F,Q1F,iTme] = PQFfm(alphaF0,alphaF1,alphaF0i,co,no,theta,B,alpha,p0*beta,p1*beta,nf,Ttr,kr,z0,z1,kc,eta,kd,ka,kdiff,T,dT,eps)

# Find extrema
peaksh, _ = find_peaks(Q1F, height=0)  
peaksm, _ = find_peaks(1-Q1F, height=0)  
peaks = np.sort(np.concatenate([peaksh,peaksm]))

plt.plot(T,Q1F)
plt.scatter(T[peaks],Q1F[peaks],s=40,color='k')
plt.axhline(Qeq1F,color='k')

coh1 = np.mean(np.abs(Q1F[peaks[0:eps]]-Qeq1F))
plt.xlim(0,200)
C1 = coh1
LNL = np.load('./files/LNLnumSize.npy')
Peqnum = np.load('./files/PeqnumSize.npy')	
Qeqnum = np.load('./files/QeqnumSize.npy')
Teqnum = np.load('./files/TeqnumSize.npy')
Cohnum = np.load('./files/CohnumSize.npy')
Peqnums = np.load('./files/PeqnumSizes.npy')	
Qeqnums = np.load('./files/QeqnumSizes.npy')
Teqnums = np.load('./files/TeqnumSizes.npy')
Cohnums = np.load('./files/CohnumSizes.npy')
sP = np.load('./files/sPnumSize.npy')	
sQ = np.load('./files/sQnumSize.npy')
sT = np.load('./files/sTnumSize.npy')
sC = np.load('./files/sCnumSize.npy')

col = ['tab:blue','tab:orange','black','tab:red']
ma = ['d','s','o','^','.']
lj = [1,1,5,5]
li = [5,1,5,1]
MS = 7; EW = 1

siP = 1; siQ = 1; siT = 1; siC = 1

fig, ax = plt.subplots(nrows=2,ncols=2,figsize=(8,4))

LNL[-1] = 15

ax[0,0].axhline(MP1,linestyle='--',label=r'$P_\mathrm{eq}^1 (\times 10)$',color='k')
ax[0,0].errorbar(LNL,Peqnum,yerr=Peqnums/siP,fmt='d',mfc='w',color='k',ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$P_\mathrm{eq,num}^1$')
ax[0,0].set_xlabel(r'$N_L$')
ax[0,0].set_ylabel(r'$P_{F,\mathrm{eq}}^1$')
ax[0,0].set_ylim(np.min(Peqnum)*0.95, np.max(Peqnum)*1.05)
ax[0,0].set_xlim(-1, 6)
ax[0,1].set_xlim(-1, 6)
ax[1,0].set_xlim(-1, 6)
ax[1,1].set_xlim(-1, 6)
ax[0,1].axhline(MQ1,linestyle='--',label=r'$Q_\mathrm{eq}^1$',color='k')
ax[0,1].errorbar(LNL,Qeqnum,yerr=Qeqnums/siQ,fmt='d',mfc='w',color='k',ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$Q_\mathrm{eq,num}^1$')
ax[0,1].set_xlabel(r'$N_L$')
ax[0,1].set_ylabel(r'$Q_{F,\mathrm{eq}}^1$')
ax[0,1].set_ylim(np.min(Qeqnum)*0.95, np.max(Qeqnum)*1.05)
ax[1,0].axhline(MT1,linestyle='--',label=r'$T_\mathrm{eq}^1 (s)$',color='k')
ax[1,0].errorbar(LNL,Teqnum,yerr=Teqnums/siT,ls='None',fmt='d',mfc='w',color='k',elinewidth=EW,ms=MS,capsize=0,label=r'$T_\mathrm{eq,num}^1 (\times 10^{-2}s)$')
ax[1,0].set_xlabel(r'$N_L$')
ax[1,0].set_ylabel(r'$T_{F,\mathrm{eq}}^1 (s)$')
ax[1,0].set_ylim(np.min(Teqnum)*0.95, np.max(Teqnum)*1.05)
ax[1,1].axhline(C1,linestyle='--',color='k')
ax[1,1].errorbar(LNL,Cohnum,yerr=Cohnums/siC,fmt='d',mfc='w',color='k',ls='None',elinewidth=EW,ms=MS,capsize=0)
ax[1,1].set_xlabel(r'$N_L$')
ax[1,1].set_ylabel(r'$\mathcal{C}_F^1$')
ax[1,1].set_ylim(np.min(Cohnum)*0.85, np.max(Cohnum)*1.05)
fig.tight_layout()
fig.subplots_adjust(hspace=0.5)

plt.savefig('./figures/MPQSize.pdf',bbox_inches='tight')

plt.show()



