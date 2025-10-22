import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
import matplotlib
from scipy.signal import find_peaks
from Distrib import PQFfr, alm, PQFfm
plt.rcParams.update({'font.size': 16, 'text.usetex' : True})


## Parameters
co = 1/2 # reward
no = 0 # 0 /NL, 1 /nL
nor = ['NL','nL']
theta = -5 # Decision threshold (<0)
alpha = 1 # foraging cost (>0)
B = 0.05 # Noise parameter (>0)
Ttr = 0.5 # Travel time
D = 0.1 # Coupling delay
dT = 0.1 # Time step
T = np.arange(1e-10,400,dT) # List of times 
nf = 12 # Number of oscillations
eps = 6 # Number of extrema used to estimate cohesion
kc = 0; eta = 1/2; kd = 0; ka = 0; kdiff = 0 # Coupling parameters
xF0 = 0; xF1 = 0 


# Analytical solution
p0 = 0.6; p1 = 0.9 # Reward proabilities
beta = 0.3 # Reduced F reward probability factor

# Numerical simulations files
kr = np.load('./files/krnumR'+str(nor[no])+'.npy')

a0L = alpha-p0; a1L = alpha - p1
Qeq0L = 1/(-2*a0L*Ttr/theta+1+a0L/a1L)
T0L = -theta/a0L
Qeq1L = 1/(-2*a1L*Ttr/theta+1+a1L/a0L)
T1L = -theta/a1L
Peq0L = Qeq0L/T0L
Peq1L = Qeq1L/T1L

# Communicated reward probabilities factors
Lz0num = np.load('./files/Lz0numR'+str(nor[no])+'.npy'); 
Lz1num = np.load('./files/Lz1numR'+str(nor[no])+'.npy')
Lz0 = Lz0num
if no==0:
        z0max = (alpha-p0*beta)/(kr*Qeq0L)
        z1max = (alpha-p1*beta)/(kr*Qeq1L)
elif no==1:
        z0max = (alpha-p0*beta)/kr
        z1max = (alpha-p1*beta)/kr
dz = 0.2 
print('z0max',z0max*p0)
print('z1max',z1max*p1)
Lz1 = np.arange(0,1/p1+dz,dz)


MP1F = np.zeros((len(Lz1),len(Lz0)))
MQ1F = np.zeros((len(Lz1),len(Lz0)))
MTF = np.zeros((len(Lz1),len(Lz0)))
C1 = np.zeros((len(Lz1),len(Lz0)))
plt.figure()
for iz0 in range(len(Lz0)):
	for iz1 in range(len(Lz1)):
                z0 = Lz0[iz0]; z1 = Lz1[iz1]
                print('z0',z0*p0,'z1',z1*p1)
                
                if no==0:
                        a0F = alpha-(beta+kr*z0*Qeq0L)*p0 
                        a1F = alpha-(beta+kr*z1*Qeq1L)*p1 
                elif no==1:
                        a0F = alpha-(beta+kr*z0)*p0 
                        a1F = alpha-(beta+kr*z1)*p1 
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
	                print('neg')

                MP1F[iz1,iz0] = Peq1F 
                MQ1F[iz1,iz0] = Qeq1F 
                MTF[iz1,iz0] = T1F

                if no==0:
                        [alphaF0,alphaF1,alphaF0i] = alm(co,no,theta,B,alpha,p0,p1,nf,Ttr,D,kr,z0,z1,kc,eta,kd,ka,kdiff,xF0,xF1,T,dT,eps)
                        [P0F,P1F,Q0F,Q1F,iTme] = PQFfm(alphaF0,alphaF1,alphaF0i,co,no,theta,B,alpha,p0*beta,p1*beta,nf,Ttr,kr,z0,z1,kc,eta,kd,ka,kdiff,T,dT,eps)
                               
                elif no==1:
                        
                        [P0F,P1F,Q0F,Q1F,iTme] = PQFfr(no,theta,B,alpha,p0,p1,beta,kr,z0,z1,nf,Ttr,D,T,dT)
                
                peaksh, _ = find_peaks(Q1F, height=0)  
                peaksm, _ = find_peaks(1-Q1F, height=0)  
                peaks = np.sort(np.concatenate([peaksh,peaksm]))
                
                coh1 = np.mean(np.abs(Q1F[peaks[0:eps]]-Qeq1F))
                
                plt.plot(T,Q1F)
                plt.scatter(T[peaks],Q1F[peaks],s=10,color='k')
                plt.axhline(Qeq1F,color='k')
                C1[iz1,iz0] = coh1

		

Qeqnum = np.load('./files/QeqnumR'+str(nor[no])+'.npy'); Peqnum = np.load('./files/PeqnumR'+str(nor[no])+'.npy'); Teqnum = np.load('./files/TeqnumR'+str(nor[no])+'.npy'); Cohnum = np.load('./files/CohnumR'+str(nor[no])+'.npy'); Qeqnums = np.load('./files/QeqnumR'+str(nor[no])+'s.npy'); Peqnums = np.load('./files/PeqnumR'+str(nor[no])+'s.npy'); Teqnums = np.load('./files/TeqnumR'+str(nor[no])+'s.npy'); Cohnums = np.load('./files/CohnumR'+str(nor[no])+'s.npy'); sQ = np.load('./files/sQnumR'+str(nor[no])+'.npy'); sP = np.load('./files/sPnumR'+str(nor[no])+'.npy'); sT = np.load('./files/sTnumR'+str(nor[no])+'.npy'); sC = np.load('./files/sCnumR'+str(nor[no])+'.npy')


print('C1',C1,Cohnum)

FT2 = 13

col = ['tab:blue','tab:orange','black','tab:red']
ma = ['d','s','o','^','.']
lj = [1,1,5,5]
li = [5,1,5,1]
MS = 7; EW = 1

fig, ax = plt.subplots(nrows=2,ncols=2,figsize=(8,4))
for iz0 in range(len(Lz0)):
        z0 = Lz0[iz0]
        z1lim = z1max
        Lz1B = Lz1[Lz1<=z1lim]; end = len(Lz1B); Lz1Bn = Lz1num[Lz1num<=z1lim]; endn = len(Lz1Bn);
        siP = 1; siQ = 1; siT = 1; siC = 1
        ax[0,0].plot(Lz1B*p1,MP1F[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$P_\mathrm{eq}^1 (\times 10)$',color=col[iz0])
        ax[0,0].errorbar(Lz1Bn*p1,Peqnum[0:endn,iz0],yerr=Peqnums[0:endn,iz0]/siP,fmt=ma[iz0],mfc='w',color=col[iz0],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$P_\mathrm{eq,num}^1$')
        ax[0,0].set_xlabel(r'$\zeta^1~(s^{-1})$')
        ax[0,0].set_ylabel(r'$P_{F,\mathrm{eq}}^1~(s^{-1})$')
        ax[0,1].plot(Lz1B*p1,MQ1F[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$Q_\mathrm{eq}^1$',color=col[iz0])
        ax[0,1].errorbar(Lz1Bn*p1,Qeqnum[0:endn,iz0],yerr=Qeqnums[0:endn,iz0]/siQ,fmt=ma[iz0],mfc='w',color=col[iz0],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$Q_\mathrm{eq,num}^1$')
        ax[0,1].set_xlabel(r'$\zeta^1~(s^{-1})$')
        ax[0,1].set_ylabel(r'$Q_{F,\mathrm{eq}}^1$')
        ax[1,0].plot(Lz1B*p1,MTF[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$T_\mathrm{eq}^1 (\times 10^{-2}s)$',color=col[iz0])
        ax[1,0].errorbar(Lz1Bn*p1,Teqnum[0:endn,iz0],yerr=Teqnums[0:endn,iz0]/siT,ls='None',fmt=ma[iz0],mfc='w',color=col[iz0],elinewidth=EW,ms=MS,capsize=0,label=r'$T_\mathrm{eq,num}^1 (\times 10^{-2}s)$')
        ax[1,0].set_xlabel(r'$\zeta^1~(s^{-1})$')
        ax[1,0].set_ylabel(r'$T_{F,\mathrm{eq}}^1~(s)$')
        ax[1,1].plot(Lz1B*p1,C1[0:end,iz0],linestyle=(0,(lj[iz0],li[iz0])),label=r'$\zeta^0=$'+str(z0*p0),color=col[iz0])
        ax[1,1].errorbar(Lz1Bn*p1,Cohnum[0:endn,iz0],yerr=Cohnums[0:endn,iz0]/siC,fmt=ma[iz0],mfc='w',color=col[iz0],ls='None',elinewidth=EW,ms=MS,capsize=0,label=r'$\zeta^0=$'+str(z0*p0))
        ax[1,1].set_xlabel(r'$\zeta^1~(s^{-1})$')
        ax[1,1].set_ylabel(r'$\mathcal{C}_F^1$')
fig.tight_layout()
fig.subplots_adjust(hspace=0.5)

plt.savefig('./figures/Mreward'+str(nor[no])+'.pdf',bbox_inches='tight')

plt.show()



