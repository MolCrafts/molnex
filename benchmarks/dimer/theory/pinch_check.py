import numpy as np
rng=np.random.default_rng(0)
def tabs(A): return np.abs(np.linalg.eigvalsh(A)).sum()
def local(H,blocks,mu=0.0):
    A=H-mu*np.eye(len(H)); A2=A@A
    return sum(np.sqrt(np.linalg.eigvalsh(A2[np.ix_(b,b)]).clip(0)).sum() for b in blocks)
# 1 bound on random block matrices
worst=1e9
for _ in range(2000):
    n=rng.integers(2,6); sizes=rng.integers(1,5,n); N=sizes.sum(); H=rng.normal(size=(N,N)); H=H+H.T
    idx=np.split(np.arange(N),np.cumsum(sizes)[:-1]); worst=min(worst,local(H,idx)-tabs(H))
print("1 min(local - exact) over 2000 random H:",worst)
# 2 methane-like: C (s,px,py,pz) + 4 H(s)
def star(dirs,a,b,eC=0.0,eH=0.0):
    n=len(dirs); H=np.zeros((4+n,4+n)); H[:4,:4]=eC*np.eye(4)
    for j,e in enumerate(dirs):
        v=np.r_[a,b*np.asarray(e)]; H[:4,4+j]=v; H[4+j,:4]=v; H[4+j,4+j]=eH
    return H,[list(range(4))]+[[4+j] for j in range(n)]
T=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
H,bl=star(T,0.5,np.sqrt(3)*0.5); print("2 methane ideal sp3: exact %.6f local %.6f"%(tabs(H),local(H,bl)))
for eps in (0.05,0.1,0.2):
    D=T+eps*rng.normal(size=T.shape); D/=np.linalg.norm(D,axis=1)[:,None]; H,bl=star(D,0.5,np.sqrt(3)*0.5)
    print("   distorted eps=%.2f exact %.6f local %.6f rel.err %.2e"%(eps,tabs(H),local(H,bl),local(H,bl)/tabs(H)-1))
H,bl=star(T,0.7,0.9); print("   other s/p ratio: exact %.6f local %.6f"%(tabs(H),local(H,bl)))
# 3 polar two-level
for d in (0.,0.5,2.):
    H=np.array([[d,1.],[1.,-d]]); print("3 polar dimer delta=%.1f exact %.6f local %.6f"%(d,tabs(H),local(H,[[0],[1]])))
H=np.array([[0.3,1.],[1.,-1.1]]); print("   mu off-centre: exact %.6f local(mu=0) %.6f local(mu=mean) %.6f"%(tabs(H),local(H,[[0],[1]]),local(H,[[0],[1]],-0.4)))
# 4 pi systems
def ring(n,closed=True):
    H=np.zeros((n,n))
    for i in range(n-1+closed): H[i,(i+1)%n]=H[(i+1)%n,i]=1
    return H
for name,H in (("ethylene",ring(2,False)),("butadiene",ring(4,False)),("benzene",ring(6))):
    print("4 %s exact %.4f atom-level %.4f"%(name,tabs(H),local(H,[[i] for i in range(len(H))])))
# 5 preferred angle of two neighbours, lone-pair gap d
for a,b,d in ((0.0,1,0.0),(0.5,1,0.0),(0.5,1,0.5),(0.577,1,0.0),(1,1,0.0)):
    th=np.linspace(60,180,2401); best=None
    for t in th:
        e=[(1,0,0),(np.cos(np.radians(t)),np.sin(np.radians(t)),0)]; H,bl=star(e,a,b,eC=d); H[:4,:4]=d*np.eye(4)
        v=local(H,bl[:1]);  best=max(best or (0,0),(v,t))
    print("5 a=%.3f b=%.1f gap=%.1f preferred angle %.1f (arccos(-a2/b2)=%.1f)"%(a,b,d,best[1],np.degrees(np.arccos(max(-1,-a*a/b/b)))))
