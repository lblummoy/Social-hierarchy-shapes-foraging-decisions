import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from scipy.signal import find_peaks
from Distrib import PQFfm, alm, PQLf
plt.rcParams.update({'font.size': 16, 'text.usetex' : True})

## Parameters
co = 3 # 2 pulsatile 1, 2.5: pulsatile 2
no = 0 # Normalization
theta = -5 # Decision threshold (<0)
alpha = 1
B = 0.05 # Noise parameter (>0)
beta = 0.3 # Reduced F reward probability factor
p0in = 0.6 # Probability to get a piece of food (0 to 1)
p1in = 0.9
eta = 1/2; kc = 0 # Coupling parameters
kr = 0; kd = 0; ka = 0; z0 = 0; z1 = 0; kdiff = 0; xF0 = 0; xF1 = 0
Ttr = 0.5 # Travel time
D = 0.1 # Coupling delay
dT = 0.1 # Time step
T = np.arange(1e-10,300,dT) # List of times
nf = 12 # Number of oscillations used to compute the theoretical distributions
eps = 6 # Number of extrema used to estimate cohesion

# Analytical solution
p0 = p0in*(1+kr)
p1 = p1in*(1+kr)
a0L = alpha-p0; a1L = alpha - p1
Qeq0L = 1/(-2*a0L*Ttr/theta+1+a0L/a1L)
T0L = -theta/a0L
Qeq1L = 1/(-2*a1L*Ttr/theta+1+a1L/a0L)
T1L = -theta/a1L
Peq0L = Qeq0L/T0L
Peq1L = Qeq1L/T1L
# Distribution 
[P0L,P1L,Q0L,Q1L] = PQLf(theta,B,alpha,p0,p1,nf,Ttr,T,dT)
# Find extrema
peaksh, _ = find_peaks(Q1L, height=0)  
peaksm, _ = find_peaks(1-Q1L, height=0)  
peaks = np.sort(np.concatenate([peaksh,peaksm]))
coh1L = np.mean(np.abs(Q1L[peaks[0:eps]]-Qeq1L))
                     

Lkcnum = np.load('./files/LkcnumCNL.npy'); Letanum = np.load('./files/LetanumCNL.npy')
Leta = Letanum
kclim = np.min([np.abs((alpha-p0*beta)/(1-0.5)),np.abs((alpha-p1*beta)/(1-0.5))])
print('kclim=',kclim)
dk = 0.025 # kc step
Lkc = np.arange(0,0.5,dk) # List of kc parameters

MP1 = np.zeros((len(Lkc),len(Leta)))
MQ1 = np.zeros((len(Lkc),len(Leta)))
MT1 = np.zeros((len(Lkc),len(Leta)))
C1 =  np.zeros((len(Lkc),len(Leta)))

Peqnum = np.load('./files/PeqnumCNL.npy')	
Qeqnum = np.load('./files/QeqnumCNL.npy')
Teqnum = np.load('./files/TeqnumCNL.npy')
Cohnum = np.load('./files/CohnumCNL.npy')
Peqnums = np.load('./files/PeqnumCNLs.npy')	
Qeqnums = np.load('./files/QeqnumCNLs.npy')
Teqnums = np.load('./files/TeqnumCNLs.npy')
Cohnums = np.load('./files/CohnumCNLs.npy')
sP = np.load('./files/sPnumCNL.npy')	
sQ = np.load('./files/sQnumCNL.npy')
sT = np.load('./files/sTnumCNL.npy')
sC = np.load('./files/sCnumCNL.npy')


plt.figure()
for ikc in range(len(Lkc)):
        for ieta in range(len(Leta)):
                kc = Lkc[ikc]; eta = Leta[ieta]
                print('kc',kc,'eta',eta)
                kclim = np.min([np.abs((alpha-p0)/(Qeq0L-eta)),np.abs((alpha-p1)/(Qeq1L-eta))])
                print('kclim',kclim)

                a0F= alpha-p0*beta - kc*(Qeq0L-eta)
                a1F= alpha-p1*beta - kc*(Qeq1L-eta)

                Qeq0F = 1/(-2*a0F*Ttr/theta +1+a0F/a1F)
                T0F = -theta/a0F
                Qeq1F = 1/(-2*a1F*Ttr/theta +1+a1F/a0F)
                T1F = -theta/a1F
                Peq0F = Qeq0F/T0F
                Peq1F = Qeq1F/T1F
                gF = a0F**(3/2)/np.sqrt(-theta*4*np.pi*B)
                
                MP1[ikc,ieta] = Peq1F 
                MQ1[ikc,ieta] = Qeq1F  
                MT1[ikc,ieta] = T1F
                if a0F<=0 or a1F<=0:
                        print(kc,'NEGATIVE')
                        MP1[ikc,ieta] = -1 
                        MQ1[ikc,ieta] = -1  
                        MT1[ikc,ieta] = -1
                print('a',a0F,a1F)

                [alphaF0,alphaF1,alphaF0i] = alm(co,no,theta,B,alpha,p0,p1,nf,Ttr,D,kr,z0,z1,kc,eta,kd,ka,kdiff,xF0,xF1,T,dT,eps)
                [P0F,P1F,Q0F,Q1F,iTme] = PQFfm(alphaF0,alphaF1,alphaF0i,co,no,theta,B,alpha,p0*beta,p1*beta,nf,Ttr,kr,z0,z1,kc,eta,kd,ka,kdiff,T,dT,eps)
                
                
                peaksh, _ = find_peaks(Q1F, height=0)  
                peaksm, _ = find_peaks(1-Q1F, height=0)  
                peaks = np.sort(np.concatenate([peaksh,peaksm]))
                
                if len(Lkc)<10:
                        plt.figure()
                        plt.title('kc='+str(kc)+',eta='+str(eta))
                plt.plot(T,Q1F)
                plt.scatter(T[peaks],Q1F[peaks],s=40,color='k')
                plt.axhline(Qeq1F,color='k')

                coh1 = np.mean(np.abs(Q1F[peaks[0:eps]]-Qeq1F))
                plt.xlim(0,200)
                C1[ikc,ieta] = coh1


col = ['tab:blue','tab:orange','black','tab:red']
ma = ['d','s','o','^','.']
lj = [1,1,5,5]
li = [5,1,5,1]
MS = 7; EW = 1

fig, ax = plt.subplots(nrows=2,ncols=2,figsize=(8,4))
for ieta in range(len(Leta)):
        eta = Leta[ieta]
        kclim = 10
        LkcB = Lkc[Lkc<=kclim]; end = len(LkcB); LkcBn = Lkcnum[Lkcnum<=kclim]; endn = len(LkcBn);
        print(Lkc,LkcB,MP1[:,ieta])
        siP = 1; siQ = 1; siT = 1; siC = 1
        ax[0,0].plot(LkcB,MP1[0:end,ieta],linestyle=(0,(lj[ieta],li[ieta])),label=r'$P_\mathrm{eq}^1 (\times 10)$',color=col[ieta])
        ax[0,0].errorbar(LkcBn,Peqnum[0:endn,ieta],yerr=Peqnums[0:endn,ieta]/siP,fmt=ma[ieta],mfc='w',color=col[ieta],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$P_\mathrm{eq,num}^1$')
        ax[0,0].set_xlabel(r'$\kappa_c~(s^{-1})$')
        ax[0,0].set_ylabel(r'$P_\mathrm{F,eq}^1~(s^{-1})$')
        ax[0,1].plot(LkcB,MQ1[0:end,ieta],linestyle=(0,(lj[ieta],li[ieta])),label=r'$Q_\mathrm{eq}^1$',color=col[ieta])
        ax[0,1].errorbar(LkcBn,Qeqnum[0:endn,ieta],yerr=Qeqnums[0:endn,ieta]/siQ,fmt=ma[ieta],mfc='w',color=col[ieta],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$Q_\mathrm{eq,num}^1$')
        ax[0,1].set_xlabel(r'$\kappa_c~(s^{-1})$')
        ax[0,1].set_ylabel(r'$Q_\mathrm{F,eq}^1$')
        ax[1,0].plot(LkcB,MT1[0:end,ieta],linestyle=(0,(lj[ieta],li[ieta])),label=r'$T_\mathrm{eq}^1 (\times 10^{-2}s)$',color=col[ieta])
        ax[1,0].errorbar(LkcBn,Teqnum[0:endn,ieta],yerr=Teqnums[0:endn,ieta]/siT,ls='None',fmt=ma[ieta],mfc='w',color=col[ieta],elinewidth=EW,ms=MS,capsize=0,label=r'$T_\mathrm{eq,num}^1 (\times 10^{-2}s)$')
        ax[1,0].set_xlabel(r'$\kappa_c~(s^{-1})$')
        ax[1,0].set_ylabel(r'$T_\mathrm{F,eq}^1~(s)$')
        ax[1,1].plot(LkcB,C1[0:end,ieta],linestyle=(0,(lj[ieta],li[ieta])),label=r'$\eta=$'+str(eta),color=col[ieta])
        ax[1,1].errorbar(LkcBn,Cohnum[0:endn,ieta],yerr=Cohnums[0:endn,ieta]/siC,fmt=ma[ieta],mfc='w',color=col[ieta],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$\eta=$'+str(eta))
        ax[1,1].set_xlabel(r'$\kappa_c~(s^{-1})$')
        ax[1,1].set_ylabel(r'$\mathcal{C}_F^1$')
fig.tight_layout()
fig.subplots_adjust(hspace=0.5)

plt.savefig('./figures/MPQCount.pdf',bbox_inches='tight')

plt.show()



