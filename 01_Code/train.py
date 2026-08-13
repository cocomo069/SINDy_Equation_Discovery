"""train.py — data-driven discovery of governing equations with SINDy (Sparse
Identification of Nonlinear Dynamics). A Lorenz trajectory is generated, derivatives
estimated, and a sparse regression (sequential thresholded least squares) over a
polynomial feature library recovers the ODE coefficients from data alone. Shows the
attractor, discovered equations, coefficient sparsity, and a forward simulation of the
identified model. Reproducible (seed=0)."""
import os,sys,numpy as np
sys.path.insert(0,os.path.abspath("../../_shared")); import mlkit as mk
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
mk.use_style(); RES="../results";FIG="../figures";ANI="../animations";[os.makedirs(d,exist_ok=True) for d in (RES,FIG,ANI)]
sig,rho,beta=10.,28.,8/3.
def lorenz(t,s): x,y,z=s; return [sig*(y-x),x*(rho-z)-y,x*y-beta*z]
t=np.linspace(0,20,5000); sol=solve_ivp(lorenz,[0,20],[1,1,1],t_eval=t,rtol=1e-9,atol=1e-9)
Xd=sol.y.T; dt=t[1]-t[0]
np.random.seed(0); Xn=Xd+np.random.normal(0,0.02,Xd.shape)
dX=np.gradient(Xn,dt,axis=0)
def library(X):
    x,y,z=X[:,0],X[:,1],X[:,2]; o=np.ones_like(x)
    feats=[o,x,y,z,x*x,x*y,x*z,y*y,y*z,z*z]
    names=["1","x","y","z","x^2","xy","xz","y^2","yz","z^2"]; return np.column_stack(feats),names
Th,names=library(Xn)
def stlsq(Th,dX,lam=0.1,it=10):
    Xi=np.linalg.lstsq(Th,dX,rcond=None)[0]
    for _ in range(it):
        small=np.abs(Xi)<lam
        for k in range(dX.shape[1]):
            big=~small[:,k]
            if big.sum(): Xi[big,k]=np.linalg.lstsq(Th[:,big],dX[:,k],rcond=None)[0]
        Xi[small]=0
    return Xi
Xi=stlsq(Th,dX,lam=0.5)
eqs=[]
for k,v in enumerate(["dx/dt","dy/dt","dz/dt"]):
    terms=[f"{Xi[i,k]:+.2f} {names[i]}" for i in range(len(names)) if Xi[i,k]!=0]
    eqs.append(v+" = "+" ".join(terms))
# simulate discovered model
def disc(t,s):
    Thx,_=library(np.array(s)[None,:]); return (Thx@Xi)[0]
sol2=solve_ivp(disc,[0,20],[1,1,1],t_eval=t,rtol=1e-8,atol=1e-8)
# figures
fig=plt.figure(figsize=(6,5)); ax=fig.add_subplot(111,projection="3d")
ax.plot(Xd[:,0],Xd[:,1],Xd[:,2],color=mk.ACCENT,lw=.4);ax.set_title("Lorenz attractor (data)")
mk.savefig(fig,f"{FIG}/fig01_attractor.png")
f,a=plt.subplots(figsize=(7.5,4)); im=a.imshow(Xi.T,cmap="coolwarm",aspect="auto",vmin=-30,vmax=30)
a.set_yticks(range(3));a.set_yticklabels(["dx/dt","dy/dt","dz/dt"]);a.set_xticks(range(len(names)));a.set_xticklabels(names,rotation=45)
for i in range(3):
    for j in range(len(names)):
        if Xi[j,i]!=0: a.text(j,i,f"{Xi[j,i]:.1f}",ha="center",va="center",fontsize=7)
a.set_title("Discovered coefficient matrix (sparse)");f.colorbar(im,ax=a,fraction=.03); mk.savefig(f,f"{FIG}/fig02_coeffs.png")
f,ax=plt.subplots(3,1,figsize=(9,6),sharex=True)
for k,(a,lab) in enumerate(zip(ax,["x","y","z"])):
    a.plot(t,Xd[:,k],color=mk.GOOD,label="true");a.plot(sol2.t,sol2.y[k],'--',color=mk.ACCENT2,label="SINDy model");a.set_ylabel(lab)
ax[0].legend();ax[-1].set_xlabel("t");ax[0].set_title("Forward simulation of identified model"); mk.savefig(f,f"{FIG}/fig03_simulation.png")
err=np.linalg.norm(Xi-np.array([[0,-sig,0,0,0,0,0,0,0,0],[0,rho,-1,0,0,0,-1,0,0,0],[0,0,0,-beta,0,1,0,0,0,0]]).T)
mk.save_metrics(f"{RES}/metrics.json",{"project":"18_SINDy","samples":len(t),"library_terms":len(names),
 "discovered_dx":eqs[0],"discovered_dy":eqs[1],"discovered_dz":eqs[2],
 "coeff_recovery_error":round(float(err),3),"noise_std":0.02,"seed":0})
print("DONE 18 |",eqs[0],"|",eqs[1],"|",eqs[2])

f,ax=plt.subplots(1,3,figsize=(13,3.6))
for a,(i,j),lab in zip(ax,[(0,1),(0,2),(1,2)],["x-y","x-z","y-z"]):
    a.plot(Xd[:,i],Xd[:,j],color=mk.ACCENT,lw=.4);a.plot(sol2.y[i],sol2.y[j],color=mk.ACCENT2,lw=.4,alpha=.7)
    a.set_xlabel(lab.split("-")[0]);a.set_ylabel(lab.split("-")[1]);a.set_title(f"{lab} projection")
ax[0].plot([],[],color=mk.ACCENT,label="data");ax[0].plot([],[],color=mk.ACCENT2,label="SINDy");ax[0].legend(fontsize=8)
mk.savefig(f,f"{FIG}/fig04_phase_projections.png")
active=np.abs(Xi).sum(1); order=np.argsort(active)[::-1]
f,a=plt.subplots(figsize=(7,4)); a.bar(range(len(names)),active[order],color=mk.ACCENT3)
a.set_xticks(range(len(names)));a.set_xticklabels(np.array(names)[order],rotation=45);a.set_title("Active library terms (total |coefficient|)")
mk.savefig(f,f"{FIG}/fig05_active_terms.png")
