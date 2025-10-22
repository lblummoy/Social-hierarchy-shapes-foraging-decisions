import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from scipy.signal import find_peaks
import matplotlib
from Distrib import PQFfm, alm, PQFfx
plt.rcParams.update({'font.size': 16, 'text.usetex' : True})


## Parameters
co = 1 # diff
no = 0 # normalized by NL (0) or nL (1)
nor = ['NL','nL']
theta = -5 # Decision threshold (<0)
alpha = 1 # Foraging cost (>0)
B = 0.05 # Noise parameter (>0)
beta = 0.3 # Reduce F reward probability factor
Ttr = 0.5 # Travel time
D = 0.1 # Coupling delay

dT = 0.1 # Time step
T = np.arange(1e-10,200,dT) # List of times
nf = 12 # Number of oscillations used to compute the theoretical distributions
eps = 6 # Number of extrema used to estimate cohesion

kc = 0; eta = 1/2; kd = 0; ka = 0; kdiff = 0; kr = 0 # Coupling parameters

# Analytical solution
p0 = 0.6; p1 = 0.9 # Reward probabilities

# Numerical simulations values
kdiff = np.load('./files/kdiffnumDi'+str(nor[no])+'.npy')

Lz0num = np.load('./files/Lz0numDi'+str(nor[no])+'.npy'); 
Lz1num = np.load('./files/Lz1numDi'+str(nor[no])+'.npy')
Lz0 = Lz0num # List of diff parameter in patch 0
dz = 0.2 # diff parameter step
if no==0:
        z1max = 4
else:
        z1max = 3
Lz1 = np.arange(0,z1max,dz) # List of diff parameter in patch 1

# Equilibrium metrics
a0L = alpha-p0; a1L = alpha - p1
Qeq0L = 1/(-2*a0L*Ttr/theta+1+a0L/a1L)
T0L = -theta/a0L
Qeq1L = 1/(-2*a1L*Ttr/theta+1+a1L/a0L)
T1L = -theta/a1L
Peq0L = Qeq0L/T0L
Peq1L = Qeq1L/T1L
ex0 = -Qeq0L*(-theta/2-B/a0L); ex1 = -Qeq1L*(-theta/2-B/a1L)
# Distributions
[pxL0,xF0,pxL1,xF1] = PQFfx(theta,B,alpha,p0,p1,nf,Ttr,T,dT)

MP1F = np.zeros((len(Lz1),len(Lz0)))
MQ1F = np.zeros((len(Lz1),len(Lz0)))
MTF = np.zeros((len(Lz1),len(Lz0)))
C1 = np.zeros((len(Lz1),len(Lz0)))
                
for iz0 in range(len(Lz0)):
        plt.figure()
        for iz1 in range(len(Lz1)):
                z0 = Lz0[iz0]; z1 = Lz1[iz1]
                print('z0=',z0,'z1=',z1)
                
                if no == 0:
                        a0F = alpha - p0*beta - kdiff*z0*ex0
                        a1F = alpha - p1*beta - kdiff*z1*ex1 
                elif no == 1:
                        a0F = alpha - p0*beta - kdiff*z0*ex0/Qeq0L
                        a1F = alpha - p1*beta - kdiff*z1*ex1/Qeq1L 
                print(a0F,a1F)
                Qeq0F = 1/(-2*a0F*Ttr/theta+1+a0F/a1F)
                T0F = -theta/a0F
                Qeq1F = 1/(-2*a1F*Ttr/theta+1+a1F/a0F)
                T1F = -theta/a1F

                Peq0F = Qeq0F/T0F
                Peq1F = Qeq1F/T1F
                if a0F<=0 or a1F<=0:
                        Peq1F = -1
                        Qeq1F = -1
                        T1F = -1

                MP1F[iz1,iz0] = Peq1F 
                MQ1F[iz1,iz0] = Qeq1F 
                MTF[iz1,iz0] = T1F

                [alphaF0,alphaF1,alphaF0i] = alm(co,no,theta,B,alpha,p0,p1,nf,Ttr,D,kr,z0,z1,kc,eta,kd,ka,kdiff,xF0,xF1,T,dT,eps)
                [P0F,P1F,Q0F,Q1F,iTme] = PQFfm(alphaF0,alphaF1,alphaF0i,co,no,theta,B,alpha,p0*beta,p1*beta,nf,Ttr,kr,z0,z1,kc,eta,kd,ka,kdiff,T,dT,eps)
                
                peaksh, _ = find_peaks(Q1F, height=0)  
                peaksm, _ = find_peaks(1-Q1F, height=0)  
                peaks = np.sort(np.concatenate([peaksh,peaksm]))
                coh1 = np.mean(np.abs(Q1F[peaks[0:eps]]-Qeq1F))
                
                plt.plot(T,Q1F)
                plt.scatter(T[peaks[0:eps]],Q1F[peaks[0:eps]],s=40)
                
                C1[iz1,iz0] = coh1

		

Qeqnum = np.load('./files/QeqnumDi'+str(nor[no])+'.npy'); Peqnum = np.load('./files/PeqnumDi'+str(nor[no])+'.npy'); Teqnum = np.load('./files/TeqnumDi'+str(nor[no])+'.npy'); Cohnum = np.load('./files/CohnumDi'+str(nor[no])+'.npy'); Qeqnums = np.load('./files/QeqnumDi'+str(nor[no])+'s.npy'); Peqnums = np.load('./files/PeqnumDi'+str(nor[no])+'s.npy'); Teqnums = np.load('./files/TeqnumDi'+str(nor[no])+'s.npy'); Cohnums = np.load('./files/CohnumDi'+str(nor[no])+'s.npy'); sQ = np.load('./files/sQnumDi'+str(nor[no])+'.npy'); sP = np.load('./files/sPnumDi'+str(nor[no])+'.npy'); sT = np.load('./files/sTnumDi'+str(nor[no])+'.npy'); sC = np.load('./files/sCnumDi'+str(nor[no])+'.npy')

FT2 = 13 # Fontsize

col = ['tab:blue','tab:orange','black','tab:red']
ma = ['d','s','o','^','.']
lj = [1,1,5,5]
li = [5,1,5,1]
MS = 7; EW = 1

fig, ax = plt.subplots(nrows=2,ncols=2,figsize=(8,4))
for iz0 in range(len(Lz0)):
        z0 = Lz0[iz0]
        z1lim = z1max
        Lz1B = Lz1; end = len(Lz1B); Lz1Bn = Lz1num; endn = len(Lz1Bn);
        print(z0,z1lim,Lz1B[-1],end) 
        siP = 1; siQ = 1; siT = 1; siC = 1
        ax[0,0].plot(Lz1B*kdiff,MP1F[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$P_\mathrm{eq}^1 (\times 10)$',color=col[iz0])
        ax[0,0].errorbar(Lz1Bn*kdiff,Peqnum[0:endn,iz0],yerr=Peqnums[0:endn,iz0]/siP,fmt=ma[iz0],mfc='w',color=col[iz0],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$P_\mathrm{eq,num}^1$')
        ax[0,0].set_xlabel(r'$\kappa_\mathrm{diff}^1~(s^{-1})$')
        ax[0,0].set_ylabel(r'$P_{F,\mathrm{eq}}^1~(s^{-1})$')
        ax[0,1].plot(Lz1B*kdiff,MQ1F[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$Q_\mathrm{eq}^1$',color=col[iz0])
        ax[0,1].errorbar(Lz1Bn*kdiff,Qeqnum[0:endn,iz0],yerr=Qeqnums[0:endn,iz0]/siQ,fmt=ma[iz0],mfc='w',color=col[iz0],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$Q_\mathrm{eq,num}^1$')
        ax[0,1].set_xlabel(r'$\kappa_\mathrm{diff}^1~(s^{-1})$')
        ax[0,1].set_ylabel(r'$Q_{F,\mathrm{eq}}^1$')
        ax[1,0].plot(Lz1B*kdiff,MTF[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$T_\mathrm{eq}^1 (\times 10^{-2}s)$',color=col[iz0])
        ax[1,0].errorbar(Lz1Bn*kdiff,Teqnum[0:endn,iz0],yerr=Teqnums[0:endn,iz0]/siT,ls='None',fmt=ma[iz0],mfc='w',color=col[iz0],elinewidth=EW,ms=MS,capsize=0,label=r'$T_\mathrm{eq,num}^1 (\times 10^{-2}s)$')
        ax[1,0].set_xlabel(r'$\kappa_\mathrm{diff}^1~(s^{-1})$')
        ax[1,0].set_ylabel(r'$T_{F,\mathrm{eq}}^1~(s)$')
        ax[1,1].plot(Lz1B*kdiff,C1[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$\kappa_\mathrm{diff}^0=$'+str(z0*kdiff),color=col[iz0])
        ax[1,1].errorbar(Lz1Bn*kdiff,Cohnum[0:endn,iz0],yerr=Cohnums[0:endn,iz0]/siC,fmt=ma[iz0],mfc='w',color=col[iz0],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$\kappa_\mathrm{diff}^0=$'+str(z0*kdiff))
        ax[1,1].set_xlabel(r'$\kappa_\mathrm{diff}^1~(s^{-1})$')
        ax[1,1].set_ylabel(r'$\mathcal{C}_F^1$')
fig.tight_layout()
fig.subplots_adjust(hspace=0.5)

plt.savefig('./figures/Mdiff'+str(nor[no])+'.pdf',bbox_inches='tight')




plt.show()



