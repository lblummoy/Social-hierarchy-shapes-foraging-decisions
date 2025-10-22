import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from matplotlib import ticker
import matplotlib
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from Distrib import PQFfm, alm
plt.rcParams.update({'font.size': 16, 'text.usetex' : True})

## Parameters
co = 2 # 2 pulsatile
no = 0 # 0 /NL, 1 /nL
nor = ['NL','nL']
theta = -5 # Decision threshold (<0)
alpha = 1 # Foraging cost
B = 0.05 # Noise parameter (>0)
beta = 0.3 # Reduce F reward probability factor
p0in = 0.6 # Probability to get a piece of food (0 to 1)
p1in = 0.9

eta = 1/2; kc = 0; kr = 0; kd = 0; ka = 0; z0 = 0; z1 = 0; kdiff = 0; xF0 = 0; xF1 = 0 # Coupling parameters
Ttr = 0.5 # Travel time
D = 0.1 # Coupling delay
dT = 0.1 # Time step
T = np.arange(1e-10,300,dT) # List of times 
nf = 12# Number of oscillations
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

# Numerical simulations files
Lkdnum = np.load('./files/LdnumP'+str(nor[no])+'.npy'); Lkanum = np.load('./files/LanumP'+str(nor[no])+'.npy')	
Lka = Lkanum

if no==0:
        dk = 1
else:
        dk = 0.2

if no==0:
        kdmax = 40
elif no==1:
        kdmax = 12

print('MAX',kdmax)

dk = 1
Lkd = np.arange(0,40,dk) 
              
MP1F = np.zeros((len(Lkd),len(Lka))); MQ1F = np.zeros((len(Lkd),len(Lka))); MTF = np.zeros((len(Lkd),len(Lka)))
C1 = np.zeros((len(Lkd),len(Lka)))


for ika in range(len(Lka)):
        plt.figure()
        for ikd in range(len(Lkd)):
                
                kd = Lkd[ikd]; ka = Lka[ika]
                plt.title(str(kd)+'_'+str(ka))
                kdlim = 50
                if kd<=kdlim:
                        print('ka=',ka,'kd=',kd)

                        if no==0:
                                a0F = alpha-p0*beta + kd*Peq0L - ka*Peq1L
                                a1F = alpha-p1*beta + kd*Peq1L - ka*Peq0L

                        if no==1:
                                a0F = alpha-p0*beta + kd*Peq0L/Qeq0L - ka*Peq1L/Qeq1L
                                a1F = alpha-p1*beta + kd*Peq1L/Qeq1L - ka*Peq0L/Qeq0L
                        print('a',a0F,a1F)
                        Qeq0F = 1/(-2*a0F*Ttr/theta+1+a0F/a1F)
                        T0F = -theta/a0F
                        Qeq1F = 1/(-2*a1F*Ttr/theta+1+a1F/a0F)
                        T1F = -theta/a1F
                        Peq0F = Qeq0F/T0F
                        Peq1F = Qeq1F/T1F
                        gL = a0L**(3/2)/np.sqrt(-theta*4*np.pi*B)
                        gF = a0F**(3/2)/np.sqrt(-theta*4*np.pi*B)
                        if a0F<=0 or a1F<=0:
                                Peq1F = -1
                                Qeq1F = -1
                                T1F = -1

                        MP1F[ikd,ika] = Peq1F 
                        MQ1F[ikd,ika] = Qeq1F 
                        MTF[ikd,ika] = T1F
                        [alphaF0,alphaF1,alphaF0i] = alm(co,no,theta,B,alpha,p0,p1,nf,Ttr,D,kr,z0,z1,kc,eta,kd,ka,kdiff,xF0,xF1,T,dT,eps)
                        [P0F,P1F,Q0F,Q1F,iTme] = PQFfm(alphaF0,alphaF1,alphaF0i,co,no,theta,B,alpha,p0*beta,p1*beta,nf,Ttr,kr,z0,z1,kc,eta,kd,ka,kdiff,T,dT,eps)

                        sig = 25
                        smoothed = gaussian_filter1d(Q1F, sigma = sig)
                        peaksh, _ = find_peaks(smoothed, height=0)  
                        peaksm, _ = find_peaks(1-smoothed, height=0)  
                        peaks = np.sort(np.concatenate([peaksh,peaksm]))
                        
                        coh1 = np.mean(np.abs(Q1F[peaks[0:eps]]-Qeq1F))
                        
                        plt.plot(T,Q1F)
                        plt.scatter(T[peaks[0:eps]],Q1F[peaks[0:eps]],s=40)
                        
                        C1[ikd,ika] = coh1

                        
                
Qeqnum = np.load('./files/QeqnumP'+str(nor[no])+'.npy'); Peqnum = np.load('./files/PeqnumP'+str(nor[no])+'.npy'); Teqnum = np.load('./files/TeqnumP'+str(nor[no])+'.npy'); Cohnum = np.load('./files/CohnumP'+str(nor[no])+'.npy'); Qeqnums = np.load('./files/QeqnumP'+str(nor[no])+'s.npy'); Peqnums = np.load('./files/PeqnumP'+str(nor[no])+'s.npy'); Teqnums = np.load('./files/TeqnumP'+str(nor[no])+'s.npy'); Cohnums = np.load('./files/CohnumP'+str(nor[no])+'s.npy'); sQ = np.load('./files/sQnumP'+str(nor[no])+'.npy'); sP = np.load('./files/sPnumP'+str(nor[no])+'.npy'); sT = np.load('./files/sTnumP'+str(nor[no])+'.npy'); sC = np.load('./files/sCnumP'+str(nor[no])+'.npy')
FT2 = 13

print('C',C1)
nsimu = np.sqrt(2)
col = ['tab:blue','tab:orange','black','tab:red']
ma = ['d','s','o','^','.']
lj = [1,1,5,5]
li = [5,1,5,1]
MS = 7; EW = 1
fig, ax = plt.subplots(nrows=2,ncols=2,figsize=(8,4))
for ika in range(len(Lka)):
        ka = Lka[ika]
        if no==0:
                kdlim = kdmax
        else:
                kdlim = kdmax 
        LkdB = Lkd[Lkd<=kdlim]; end = len(LkdB); LkdBn = Lkdnum[Lkdnum<=kdlim]; endn = len(LkdBn);
        siP = 1; siQ = 1; siT = 1; siC = 1
        ax[0,0].plot(LkdB,MP1F[0:end,ika],linestyle=(0,(lj[ika],li[ika])),label=r'$P_\mathrm{eq}^1 (\times 10)$',color=col[ika])
        ax[0,0].errorbar(LkdBn,Peqnum[0:endn,ika],yerr=Peqnums[0:endn,ika]/siP,fmt=ma[ika],mfc='w',color=col[ika],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$P_\mathrm{eq,num}^1$')
        ax[0,0].set_xlabel(r'$\kappa_d$')
        ax[0,0].set_ylabel(r'$P_{F,\mathrm{eq}}^1~(s^{-1})$')
        ax[0,1].plot(LkdB,MQ1F[0:end,ika],linestyle=(0,(lj[ika],li[ika])),label=r'$Q_\mathrm{eq}^1$',color=col[ika])
        ax[0,1].errorbar(LkdBn,Qeqnum[0:endn,ika],yerr=Qeqnums[0:endn,ika]//siQ,fmt=ma[ika],mfc='w',color=col[ika],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$Q_\mathrm{eq,num}^1$')
        ax[0,1].set_xlabel(r'$\kappa_d$')
        ax[0,1].set_ylabel(r'$Q_{F,\mathrm{eq}}^1$')
        ax[1,0].plot(LkdB,MTF[0:end,ika],linestyle=(0,(lj[ika],li[ika])),label=r'$T_\mathrm{eq}^1 (\times 10^{-2}s)$',color=col[ika])
        ax[1,0].errorbar(LkdBn,Teqnum[0:endn,ika],yerr=Teqnums[0:endn,ika]/siT,ls='None',fmt=ma[ika],mfc='w',color=col[ika],elinewidth=EW,ms=MS,capsize=0,label=r'$T_\mathrm{eq,num}^1 (\times 10^{-2}s)$')
        ax[1,0].set_xlabel(r'$\kappa_d$')
        ax[1,0].set_ylabel(r'$T_{F,\mathrm{eq}}^1 (s)$')
        ax[1,1].plot(LkdB,C1[0:end,ika],linestyle=(0,(lj[ika],li[ika])),label=r'$\kappa_a=$'+str(ka),color=col[ika])
        ax[1,1].errorbar(LkdBn,Cohnum[0:endn,ika],yerr=Cohnums[0:endn,ika]/siC,fmt=ma[ika],mfc='w',color=col[ika],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$\kappa_a=$'+str(ka))
        ax[1,1].set_xlabel(r'$\kappa_d$')
        ax[1,1].set_ylabel(r'$\mathcal{C}_F^1$')
fig.tight_layout()
fig.subplots_adjust(hspace=0.5)

plt.savefig('./figures/Mpulse'+str(nor[no])+'.pdf',bbox_inches='tight')

plt.show()



