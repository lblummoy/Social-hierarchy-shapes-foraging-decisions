import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from NumSimu2H import Simu
plt.rcParams.update({'font.size': 18})
FT = 18

co = 3 # 0 no coupling, 1/2 reward coupling only, 1 diff coupling, 2 pulsatile, 3 counting (no=0), 4 NL size (no=1)
no = 0 # 0 norm by NL, 1 norm by nL


## Parameters
theta = -5 # Decision threshold (<0)

alpha = 1
B = 0.05 # Noise parameter (>0)
p0 = 0.6 # Probability to get a piece of food (0 to 1)
p1 = 0.9
beta = 0.3 # Reducing factor of reward probability for F agents

xF0 = 0; xF1 = 0
dep = 0 #0: non-depleting, 1: depleting
Am = 200
iDeltar = 1
NL = 200 # L group size
NF = 200 #F group size

name = ['R','Di','P','C']
nor = ['NL','nL']
kr = 0; kdiff = 0; kd = 0; ka = 0; kc = 0; eta = 1/2; z0 = 0; z1 = 0 # Default coupling parameters


Ttr = 0.5 # Travel time
D = 0.1 # Coupling delay
tf = 250 # Duration of the simulation
dt = 0.001# Time step

Deltar = iDeltar*dt
Lt = np.arange(1e-10,tf,dt) # List of times
nsimu = 20 # Number of simulations

eps= 6 # Number of extrema used to estimate cohesion
e = dt # Time step to compute P 
Lf = 100 # Duration at the end of the simulation to compute the equilibrium metrics by averaging

# Equilibrium theoretical metrics
a0L = alpha-p0; a1L = alpha - p1
Qeq0L = 1/(-2*a0L*Ttr/theta+1+a0L/a1L)
T0L = -theta/a0L
Qeq1L = 1/(-2*a1L*Ttr/theta+1+a1L/a0L)
T1L = -theta/a1L
Peq0L = Qeq0L/T0L
Peq1L = Qeq1L/T1L


def Me(alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu,eps):
                [LTb,LTbF,LT0L,LT1L,Lpatch0L,Lpatch1L,LT0F,LT1F,LTeq,Lpatch0F,Lpatch1F,Tm1,Tm2,Tm3,Tm4] = Simu(B,alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu)

                Q1F = np.sum(Lpatch1F,axis=0)/(NF*nsimu)
                # Smooth filter parameter
                if co==0 or co==1 or co==2 or co==3:
                        sig = 150#100#40#20
                elif co==1/2:
                        sig = 150
                if dt==0.05:        
                        sig = 35
                if co==1 and no==1:
                        sig = 20#50
                if dt==0.02:
                        sig = 50
                if co==2 and no==1 and dt==0.02:
                        sig = 150        
                if dt==0.001:
                        sig = 200
                print('sig=',sig)
                smoothed = gaussian_filter1d(Q1F, sigma = sig)
                peaksh, _ = find_peaks(smoothed, height=0)  
                peaksm, _ = find_peaks(1-smoothed, height=0)  
                peaks = np.sort(np.concatenate([peaksh,peaksm]))
                
                                
                P1F = np.sum(LTbF,axis=0)/(NF*nsimu*e); 
                Peq = np.mean(P1F[-int(Lf/(dt)):]); Peqs = np.std(np.mean(LTbF[:,-int(Lf/(dt)):]/(e*NF),axis=1))
                sP = np.size(np.mean(LTbF[:,-int(Lf/(dt)):],axis=1))
              
           
                Qend = Lpatch1F[:,-int(Lf/dt):]/NF
                Qeq = np.mean(Qend); Qeqs = np.std(np.mean(Qend,axis=1)); sQ = np.size(np.mean(Qend,axis=1))
                Teq = np.mean(LTeq); Teqs = np.std(LTeq); sT = np.size(LTeq)#,axis=0)

                               
                coh1 = np.mean(np.abs(Q1F[peaks[0:eps]]-Qeq))
                coh1s = np.std(np.mean(np.abs(Lpatch1F[:,peaks[0:eps]]/NF-Qeq),axis=1))       
                sC = np.size(Lpatch1F[:,0]/NF)

                return [Peq,Peqs,sP,Qeq,Qeqs,sQ,Teq,Teqs,sT,coh1,coh1s,sC]



# Parameters for each condition and save files
if co==1/2:
        
        if no==0:
                kr = 0.5
                Lz0 = [0,1/p0*0.5,1/p0]
                Lz1 = [0,0.25,0.5,0.75,1]
        elif no==1:
                kr = 0.5
                Lz0 = [0,1/p0*0.5,1/p0]
                Lz1 = [0,0.25,0.5,0.75,1]
                        

        Qeq = np.zeros((len(Lz1),len(Lz0))); Peq = np.zeros((len(Lz1),len(Lz0))); Teq = np.zeros((len(Lz1),len(Lz0))); C = np.zeros((len(Lz1),len(Lz0))); Qeqs = np.zeros((len(Lz1),len(Lz0))); Peqs = np.zeros((len(Lz1),len(Lz0))); Teqs = np.zeros((len(Lz1),len(Lz0))); Cs = np.zeros((len(Lz1),len(Lz0))); sQ = np.zeros((len(Lz1),len(Lz0))); sP = np.zeros((len(Lz1),len(Lz0))); sT = np.zeros((len(Lz1),len(Lz0))); sC = np.zeros((len(Lz1),len(Lz0)))
        for iz1 in range(len(Lz1)):
                for iz0 in range(len(Lz0)):
                        z1  = Lz1[iz1]; z0 = Lz0[iz0]
                        if no==0:
                                z1max = (alpha-p1*beta)/(kr*Qeq1L)
                                print('max=',z1max)
                        elif no==1:
                                z1max = (alpha-p1*beta)/kr
                        if z1<=z1max:
                                print('z1=',z1,'z0=',z0)
                                [Peq_,Peqs_,sP_,Qeq_,Qeqs_,sQ_,Teq_,Teqs_,sT_,coh1_,coh1s_,sC_] =Me(alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu,eps)
                                Peq[iz1,iz0] = Peq_; Peqs[iz1,iz0] = Peqs_; sP[iz1,iz0]=sP_
                                Qeq[iz1,iz0] = Qeq_; Qeqs[iz1,iz0] = Qeqs_; sQ[iz1,iz0]=sQ_
                                Teq[iz1,iz0] = Teq_; Teqs[iz1,iz0] = Teqs_; sT[iz1,iz0]=sT_
                                C[iz1,iz0] = coh1_; Cs[iz1,iz0] = coh1s_; sC[iz1,iz0]=sC_

        np.save('./files/Lz1numR'+str(nor[no])+'.npy',Lz1); np.save('./files/Lz0numR'+str(nor[no])+'.npy',Lz0); np.save('./files/krnumR'+str(nor[no])+'.npy',kr) 


if co==1:
        
        kdiff = 1; 
        ex0 = -Qeq0L*(-theta/2-B/a0L); ex1 = -Qeq1L*(-theta/2-B/a1L)
        Lz0 = [0,1,2]
        Lz1 = [0,0.75,1.5,2.25,3]
        if no==1:
                Lz0 = [0,0.25,0.5]
                Lz1 = [0,0.5,1,1.5,2]

        Qeq = np.zeros((len(Lz1),len(Lz0))); Peq = np.zeros((len(Lz1),len(Lz0))); Teq = np.zeros((len(Lz1),len(Lz0))); C = np.zeros((len(Lz1),len(Lz0))); Qeqs = np.zeros((len(Lz1),len(Lz0))); Peqs = np.zeros((len(Lz1),len(Lz0))); Teqs = np.zeros((len(Lz1),len(Lz0))); Cs = np.zeros((len(Lz1),len(Lz0))); sQ = np.zeros((len(Lz1),len(Lz0))); sP = np.zeros((len(Lz1),len(Lz0))); sT = np.zeros((len(Lz1),len(Lz0))); sC = np.zeros((len(Lz1),len(Lz0)))
        for iz1 in range(len(Lz1)):
                for iz0 in range(len(Lz0)):
                        z1  = Lz1[iz1]; z0 = Lz0[iz0]
                        print('z1=',z1,'z0=',z0)
                        [Peq_,Peqs_,sP_,Qeq_,Qeqs_,sQ_,Teq_,Teqs_,sT_,coh1_,coh1s_,sC_] =Me(alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu,eps)
                        Peq[iz1,iz0] = Peq_; Peqs[iz1,iz0] = Peqs_; sP[iz1,iz0]=sP_
                        Qeq[iz1,iz0] = Qeq_; Qeqs[iz1,iz0] = Qeqs_; sQ[iz1,iz0]=sQ_
                        Teq[iz1,iz0] = Teq_; Teqs[iz1,iz0] = Teqs_; sT[iz1,iz0]=sT_
                        C[iz1,iz0] = coh1_; Cs[iz1,iz0] = coh1s_; sC[iz1,iz0]=sC_

        np.save('./files/Lz1numDi'+str(nor[no])+'.npy',Lz1); np.save('./files/Lz0numDi'+str(nor[no])+'.npy',Lz0); np.save('./files/kdiffnumDi'+str(nor[no])+'.npy',kdiff) 

if co==2:
        if no==0:
                Lkd = [0,7.5,15,22.5,30]
                Lka = [0,10,20]
        elif no==1:
                Lkd = [0,2.5,5,7.5,10] 
                Lka = [0,3.5,5]  
        Qeq = np.zeros((len(Lkd),len(Lka))); Peq = np.zeros((len(Lkd),len(Lka))); Teq = np.zeros((len(Lkd),len(Lka))); C = np.zeros((len(Lkd),len(Lka))); Qeqs = np.zeros((len(Lkd),len(Lka))); Peqs = np.zeros((len(Lkd),len(Lka))); Teqs = np.zeros((len(Lkd),len(Lka))); Cs = np.zeros((len(Lkd),len(Lka))); sQ = np.zeros((len(Lkd),len(Lka))); sP = np.zeros((len(Lkd),len(Lka))); sT = np.zeros((len(Lkd),len(Lka))); sC = np.zeros((len(Lkd),len(Lka)))
        for ikd in range(len(Lkd)):
                for ika in range(len(Lka)):
                        kd  = Lkd[ikd]; ka = Lka[ika]
                        if no==0:
                                kdlim = 50
                        else:
                                kdlim = 50
                        print('kdlim=',kdlim)
                        if kd<=kdlim:
                                print('kd=',kd,'ka=',ka)
                                [Peq_,Peqs_,sP_,Qeq_,Qeqs_,sQ_,Teq_,Teqs_,sT_,coh1_,coh1s_,sC_] =Me(alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu,eps)
                                Peq[ikd,ika] = Peq_; Peqs[ikd,ika] = Peqs_; sP[ikd,ika]=sP_
                                Qeq[ikd,ika] = Qeq_; Qeqs[ikd,ika] = Qeqs_; sQ[ikd,ika]=sQ_
                                Teq[ikd,ika] = Teq_; Teqs[ikd,ika] = Teqs_; sT[ikd,ika]=sT_
                                C[ikd,ika] = coh1_; Cs[ikd,ika] = coh1s_; sC[ikd,ika]=sC_

        np.save('./files/LdnumP'+str(nor[no])+'.npy',Lkd); np.save('./files/LanumP'+str(nor[no])+'.npy',Lka) 
                
if co==3:
        Lkc = [0,0.1,0.2,0.3,0.4]
        Leta = [0.25,0.5,0.75]
        Qeq = np.zeros((len(Lkc),len(Leta))); Teq = np.zeros((len(Lkc),len(Leta))); C = np.zeros((len(Lkc),len(Leta))); Peq = np.zeros((len(Lkc),len(Leta)))
        Qeqs = np.zeros((len(Lkc),len(Leta))); Teqs = np.zeros((len(Lkc),len(Leta))); Cs = np.zeros((len(Lkc),len(Leta))); Peqs = np.zeros((len(Lkc),len(Leta)))
        sQ = np.zeros((len(Lkc),len(Leta))); sT =np.zeros((len(Lkc),len(Leta))); sC = np.zeros((len(Lkc),len(Leta))); sP = np.zeros((len(Lkc),len(Leta)))
        for ikc in range(len(Lkc)):
                for ieta in range(len(Leta)):
                        kc  = Lkc[ikc]; eta = Leta[ieta]
                        print('kc='+str(kc)+'eta='+str(eta))
                        [Peq_,Peqs_,sP_,Qeq_,Qeqs_,sQ_,Teq_,Teqs_,sT_,coh1_,coh1s_,sC_] =Me(alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu,eps)
                        Peq[ikc,ieta] = Peq_; Peqs[ikc,ieta] = Peqs_; sP[ikc,ieta] = sP_
                        Qeq[ikc,ieta] = Qeq_; Qeqs[ikc,ieta] = Qeqs_; sQ[ikc,ieta] = sQ_
                        Teq[ikc,ieta] = Teq_; Teqs[ikc,ieta] = Teqs_; sT[ikc,ieta] = sT_
                        C[ikc,ieta] = coh1_; Cs[ikc,ieta] = coh1s_; sC[ikc,ieta] = sC_

        np.save('./files/LkcnumC'+str(nor[no])+'.npy',Lkc); np.save('./files/LetanumC'+str(nor[no])+'.npy',Leta)
        



if co<4:    
        np.save('./files/Qeqnum'+str(name[int(co)])+str(nor[no])+'.npy',Qeq); np.save('./files/Teqnum'+str(name[int(co)])+str(nor[no])+'.npy',Teq); 
        np.save('./files/Cohnum'+str(name[int(co)])+str(nor[no])+'.npy',C); 
        np.save('./files/Peqnum'+str(name[int(co)])+str(nor[no])+'.npy',Peq); np.save('./files/Qeqnum'+str(name[int(co)])+str(nor[no])+'s.npy',Qeqs); np.save('./files/Teqnum'+str(name[int(co)])+str(nor[no])+'s.npy',Teqs); 
        np.save('./files/Cohnum'+str(name[int(co)])+str(nor[no])+'s.npy',Cs); 
        np.save('./files/Peqnum'+str(name[int(co)])+str(nor[no])+'s.npy',Peqs);np.save('./files/sQnum'+str(name[int(co)])+str(nor[no])+'.npy',sQ); np.save('./files/sTnum'+str(name[int(co)])+str(nor[no])+'.npy',sT); np.save('./files/sCnum'+str(name[int(co)])+str(nor[no])+'.npy',sC); np.save('./files/sPnum'+str(name[int(co)])+str(nor[no])+'.npy',sP)


if co == 4: # Size
        LNL = [0,1,2,3,4,5,200]

        kc = 0.2; eta = 0.25
        Qeq = np.zeros(len(LNL)); Teq = np.zeros(len(LNL)); C = np.zeros(len(LNL)); Peq = np.zeros(len(LNL))
        Qeqs = np.zeros(len(LNL)); Teqs = np.zeros(len(LNL)); Cs = np.zeros(len(LNL)); Peqs = np.zeros(len(LNL))
        sQ = np.zeros(len(LNL)); sT = np.zeros(len(LNL)); sC = np.zeros(len(LNL)); sP = np.zeros(len(LNL))
        for iNL in range(len(LNL)):
                NL = LNL[iNL]
                if NL==0:
                        co=0
                else:
                        co=3
                [Peq_,Peqs_,sP_,Qeq_,Qeqs_,sQ_,Teq_,Teqs_,sT_,coh1_,coh1s_,sC_] =Me(alpha,theta,B,p0,p1,beta,dep,Am,iDeltar,NL,NF,Ttr,D,co,no,kr,z0,z1,kdiff,kd,ka,kc,eta,e,Lf,Lt,dt,nsimu,eps)
                Peq[iNL] = Peq_; Peqs[iNL] = Peqs_; sP[iNL] = sP_
                Qeq[iNL] = Qeq_; Qeqs[iNL] = Qeqs_; sQ[iNL] = sQ_
                Teq[iNL] = Teq_; Teqs[iNL] = Teqs_; sT[iNL] = sT_
                C[iNL] = coh1_; Cs[iNL] = coh1s_; sC[iNL] = sC_

        np.save('./files/LNLnumSize.npy',LNL) 
        np.save('./files/QeqnumSize.npy',Qeq); np.save('./files/TeqnumSize.npy',Teq); 
        np.save('./files/CohnumSize.npy',C); 
        np.save('./files/PeqnumSize.npy',Peq); np.save('./files/QeqnumSizes.npy',Qeqs); np.save('./files/TeqnumSizes.npy',Teqs); 
        np.save('./files/CohnumSizes.npy',Cs); 
        np.save('./files/PeqnumSizes.npy',Peqs);np.save('./files/sQnumSize.npy',sQ); np.save('./files/sTnumSize.npy',sT); np.save('./files/sCnumSize.npy',sC); np.save('./files/sPnumSize.npy',sP)



plt.show()
