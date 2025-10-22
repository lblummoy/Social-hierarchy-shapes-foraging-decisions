import matplotlib.pyplot as plt
import numpy as np
import scipy as sc
from NumSimu2H import Simu
plt.rcParams.update({'font.size': 18})

def Psif(theta,B,alpha,p,T):
        Psi = -theta/np.sqrt(4*np.pi*B*T**3)*(np.exp(-(theta+alpha*T-p*T)**2/(4*B*T)))
        return Psi

def Omegaf(theta,B,alpha,p,T):
	Omega = sc.stats.norm.cdf((-theta-(alpha-p)*T)/np.sqrt(2*B*T)) - np.exp(-(alpha-p)*theta/B)*sc.stats.norm.cdf((theta-(alpha-p)*T)/np.sqrt(2*B*T))
	return Omega
	
	
# Distributions for L agents	
def PQLf(theta,B,alpha,p0,p1,nf,Ttr,T,dT):
	Psi = Psif(theta,B,alpha,p0,T)
	P0 = Psi.copy(); P1 = 0; P1a = 0; 
	for n in range(1,nf):
		Tp = T-n*Ttr; Tp[Tp<=0] = 1e-10
		Pn0 = -theta*(n+1)/np.sqrt(4*np.pi*B*Tp**3)*(np.exp(-(theta*(n+1)+(alpha-p0)*Tp)**2/(4*B*Tp)))
		Pn1 = -theta*n/np.sqrt(4*np.pi*B*Tp**3)*(np.exp(-(theta*n+(alpha-p1)*Tp)**2/(4*B*Tp)))
		P0 += np.convolve(Pn0,Pn1)[:len(T)]*dT

		Tp2 = T-(n-1)*Ttr; Tp2[Tp2<=0] = 1e-10
		Pp0 = -theta*n/np.sqrt(4*np.pi*B*Tp2**3)*(np.exp(-(theta*n+(alpha-p0)*Tp2)**2/(4*B*Tp2)))
		Pp1 = -theta*n/np.sqrt(4*np.pi*B*Tp**3)*(np.exp(-(theta*n+(alpha-p1)*Tp)**2/(4*B*Tp)))
		P1 += np.convolve(Pp0,Pp1)[:len(T)]*dT

		Pp0a = -theta*n/np.sqrt(4*np.pi*B*Tp**3)*(np.exp(-(theta*n+(alpha-p0)*Tp)**2/(4*B*Tp)))
		P1a += np.convolve(Pp0a,Pp1)[:len(T)]*dT

		if n==1:
			P0a = -theta/np.sqrt(4*np.pi*B*Tp**3)*(np.exp(-(theta+(alpha-p0)*Tp)**2/(4*B*Tp)))
		Tp3 = T-(n+1)*Ttr
		Tp3[Tp3<=0] = 1e-10
		Pn1a = -theta*n/np.sqrt(4*np.pi*B*Tp3**3)*(np.exp(-(theta*n+(alpha-p1)*Tp3)**2/(4*B*Tp3)))
		P0a += np.convolve(Pn0,Pn1a)[:len(T)]*dT
		
	# Q functions
	Q0 = np.cumsum(P1a-P0);	Q0 = (Q0+1/dT)*dT
	Q1 = np.cumsum(P0a-P1);	Q1 = Q1*dT
	return [P0,P1,Q0,Q1]
	
'''def PQLf2(theta,B,alpha,p0,p1,nf,Ttr,T,dT):
        iTtr = int(Ttr/dT)	
        Psi0 = Psif(theta,B,alpha,p0,T)
        Psi1 = Psif(theta,B,alpha,p1,T)
        Pnu0 = np.zeros((nf,len(T))); Pnu1 = np.zeros((nf,len(T)))
        Pnu0[0] = Psi0.copy(); P1 = 0
        for n in range(1,nf):
                Pnu1[n-1,:] = np.convolve(Psi1,np.roll(Pnu0[n-1],iTtr))[:len(T)]*dT         
                Pnu0[n,:] = np.convolve(Psi0,np.roll(Pnu1[n-1],iTtr))[:len(T)]*dT
                
        P0 = np.sum(Pnu0,axis=0)
        P1 = np.sum(Pnu1,axis=0)
        # Q functions
        Q0 = np.cumsum(np.roll(P1,iTtr)-P0);	Q0 = (Q0+1/dT)*dT
        Q1 = np.cumsum(np.roll(P0,iTtr)-P1);	Q1 = Q1*dT
        return [P0,P1,Q0,Q1]
'''

# Effective drift term
def alm(co,no,theta,B,alpha,p0,p1,nf,Ttr,D,kr,z0,z1,kc,eta,kd,ka,kdiff,xF0,xF1,T,dT,eps):
        
        [P0L,P1L,Q0L,Q1L] = PQLf(theta,B,alpha,p0,p1,nf,Ttr,T,dT)
        iTtr = int(Ttr/dT) ; iD = int(D/dT)
        if co==1/2:
                if no==0:
                        alphaF0_ = alpha - kr*z0*Q0L*p0
                        alphaF1_ = alpha - kr*z1*Q1L*p1
        if co==1:
                if no==0:
                        alphaF0_ = alpha - kdiff*z0*xF0
                        alphaF1_ = alpha - kdiff*z1*xF1
                elif no==1:
                        alphaF0_ = alpha - kdiff*z0*xF0/(Q0L+1e-10)
                        alphaF1_ = alpha - kdiff*z1*xF1/(Q1L+1e-10)
        if co==3:
                alphaF0_ = alpha - kc*(Q0L-eta)
                alphaF1_ = alpha - kc*(Q1L-eta)
        elif co==2:
                if no==0: 
                        alphaF0_ = alpha + kd*P0L - ka*P1L
                        alphaF1_ = alpha + kd*P1L - ka*P0L
                elif no==1: 
                        alphaF0_ = alpha + kd*P0L/(Q0L+1e-10) - ka*P1L/(Q1L+1e-10)
                        alphaF1_ = alpha + kd*P1L/(Q1L+1e-10) - ka*P0L/(Q0L+1e-10)                
        alphaF0_ = np.roll(alphaF0_,iD); alphaF1_ = np.roll(alphaF1_,iD)
        alphaF0_[0:iD] = alpha; alphaF1_[0:iD] = alpha 
        alphaF0i = np.cumsum(alphaF0_)/np.arange(1,len(T)+1,1)
        
        mT = np.array([T]*len(T))
        MT = mT.T - mT
        MT = MT*np.heaviside(MT,0)
        ma0_ = np.array([alphaF0_]*len(T)).T ; ma1_ = np.array([alphaF1_]*len(T)).T 
        tri = np.tril(np.ones((len(T),len(T))))
        ma0_ = ma0_*tri; ma1_ = ma1_*tri
        ma0 = np.cumsum(ma0_,axis=0)/(MT+dT)*dT
        ma1 = np.cumsum(ma1_,axis=0)/(MT+dT)*dT
        return [ma0,ma1,alphaF0i]

# F distributions
def PQFfm(alphaF0,alphaF1,alphaF0i,co,no,theta,B,alpha,p0,p1,nf,Ttr,kr,z0,z1,kc,eta,kd,ka,kdiff,T,dT,eps):

        iTtr = int(Ttr/dT)  
        t0 = np.array([T]*len(T)); t1 = t0.T; Tm = t1-t0-Ttr; Tm[Tm<=0] = 1e-10
    
        Psin0 = Psif(theta,B,alphaF0,p0,Tm)
        Psin1 = Psif(theta,B,alphaF1,p1,Tm) 

        Psi0 = Psif(theta,B,alphaF0i,p0,T)
        Psi0 = Psi0/(np.sum(Psi0)*dT)
        P0 = Psi0.copy(); P1 = 0 
        PTn_1 = P0.copy()  
        LTme0 = []; LTme1 = []
        Tme0 = np.sum(T*Psi0*dT); iTme0 = np.where(np.abs(T-Tme0)==np.min(np.abs(T-Tme0)))[0][0]
        LTme0.append(iTme0)
        
        for n in range(2,nf):
                if n%2==0:
                        PTn = np.dot(Psin1,PTn_1)
                        PTn = PTn/(np.sum(PTn)*dT)
                        P1 += PTn.copy()
                    
                else:
                        PTn = np.dot(Psin0,PTn_1) 
                        PTn = PTn/(np.sum(PTn)*dT)
                        P0 += PTn.copy()
    
                PTn_1 = PTn.copy()        
                
        # Q functions
        Q0 = np.cumsum(np.roll(P1,iTtr)-P0);	Q0 = (Q0+1/dT)*dT
        Q1 = np.cumsum(np.roll(P0,iTtr)-P1);	Q1 = Q1*dT

        return [P0,P1,Q0,Q1,LTme1]

	
# F distributions with reward coupling normalized by nL
def PQFfr(no,theta,B,alpha,p0in,p1in,beta,kr,z0,z1,nf,Ttr,D,T,dT):
        iTtr = int(Ttr/dT); iD = int(D/dT)	
        p0 = p0in*(beta+kr*z0)
        p1 = p1in*(beta+kr*z1)
        
        Psi0 = Psif(theta,B,alpha,p0,T)
        Psi1 = Psif(theta,B,alpha,p1,T)
        Pnu0 = np.zeros((nf,len(T))); Pnu1 = np.zeros((nf,len(T)))
        Pnu0[0] = Psi0.copy(); P1 = 0
        LTme1 = []
        for n in range(1,nf):
                Pnu1[n-1,:] = np.convolve(Psi1,np.roll(Pnu0[n-1],iTtr))[:len(T)]*dT         
                Pnu0[n,:] = np.convolve(Psi0,np.roll(Pnu1[n-1],iTtr))[:len(T)]*dT
                Tme1 = np.sum(T*Pnu1*dT); iTme1 = np.where(np.abs(T-Tme1)==np.min(np.abs(T-Tme1)))[0][0]
                LTme1.append(iTme1)

        P0 = np.sum(Pnu0,axis=0)
        P1 = np.sum(Pnu1,axis=0)

        # Q functions
        Q0 = np.cumsum(np.roll(P1,iTtr)-P0);	Q0 = (Q0+1/dT)*dT
        Q1 = np.cumsum(np.roll(P0,iTtr)-P1);	Q1 = Q1*dT
        return [P0,P1,Q0,Q1,LTme1]
        
# L mean decision variable xL
def PQFfx(theta,B,alpha,p0,p1,nf,Ttr,T,dT):	
        a0 = alpha-p0; a1 = alpha - p1
        dx = 0.01
        xL = np.arange(-1,-theta,dx)
        xLm = np.array([xL]*len(T)).T
        Tm = np.array([T]*len(xL))
        pxL0i = np.exp(-(xLm-a0*Tm)**2/(4*B*Tm)) - np.exp(-a0*theta/B-(xLm+2*theta-a0*Tm)**2/(4*B*Tm))
        pxL0i = pxL0i/np.sqrt(4*np.pi*B*T)
        pxL1i = np.exp(-(xLm-a1*Tm)**2/(4*B*Tm)) - np.exp(-a1*theta/B-(xLm+2*theta-a1*Tm)**2/(4*B*Tm))
        pxL1i = pxL1i/np.sqrt(4*np.pi*B*T)
        
        [P0L,P1L,Q0L,Q1L] = PQLf(theta,B,alpha,p0,p1,nf,Ttr,T,dT) 

        
        pxL0 = pxL0i.copy(); pxL1 = np.zeros((len(xL),len(T)))

        for ix in range(len(xL)):
                pxL0[ix,:] += np.convolve(P1L,pxL0i[ix,:])[:len(T)]*dT
                pxL1[ix,:] += np.convolve(P0L,pxL1i[ix,:])[:len(T)]*dT
        
        xF0 = -np.sum(xLm*pxL0,axis=0)*dx
        xF1 = -np.sum(xLm*pxL1,axis=0)*dx

        return [pxL0,xF0,pxL1,xF1]       
        



