"""Orthogonal sp tight-binding (Harrison-like), H: 1s, C: 2s 2p."""
import numpy as np
ES,EP,EH=-17.5,-9.0,-13.6
PAR={('C','H'):dict(ss=-6.5,sp=6.2), ('C','C'):dict(ss=-5.0,sp=4.7,pps=5.5,ppp=-1.55), ('H','H'):dict(ss=-4.0)}
CHSIGN=1.0
def build(sym,pos,bonds,hh=False):
    pos=np.asarray(pos,float); norb=[4 if s=='C' else 1 for s in sym]
    off=np.cumsum([0]+norb); n=off[-1]; H=np.zeros((n,n))
    for i,s in enumerate(sym):
        if s=='C': H[off[i],off[i]]=ES; H[off[i]+1:off[i]+4,off[i]+1:off[i]+4]=EP*np.eye(3)
        else: H[off[i],off[i]]=EH
    nb=[[] for _ in sym]
    for i,j in bonds:
        nb[i].append(j); nb[j].append(i)
        l=pos[j]-pos[i]; l/=np.linalg.norm(l)
        key=tuple(sorted((sym[i],sym[j]))); p=PAR[key]
        B=np.zeros((norb[i],norb[j])); B[0,0]=p['ss']
        sg = CHSIGN if key==('C','H') else 1.0
        if sym[j]=='C': B[0,1:4]= l*p['sp']*sg          # <s_i|H|p_j> = l_ij Vsp
        if sym[i]=='C': B[1:4,0]=-l*p['sp']*sg
        if sym[i]=='C' and sym[j]=='C': B[1:4,1:4]=np.outer(l,l)*(p['pps']-p['ppp'])+np.eye(3)*p['ppp']
        H[off[i]:off[i+1],off[j]:off[j+1]]=B; H[off[j]:off[j+1],off[i]:off[i+1]]=B.T
    Ne=sum(4 if s=='C' else 1 for s in sym)
    return H,nb,norb,Ne

def ethylene(twist_deg,hch=120.0,rcc=1.34,rch=1.09):
    a=np.radians(hch/2); t=np.radians(twist_deg)
    c1=np.array([0,0,0.]); c2=np.array([rcc,0,0.])
    h=[c1+rch*np.array([-np.cos(a), np.sin(a),0]), c1+rch*np.array([-np.cos(a),-np.sin(a),0])]
    for s in (1,-1):
        h.append(c2+rch*np.array([np.cos(a), s*np.sin(a)*np.cos(t), s*np.sin(a)*np.sin(t)]))
    return ['C','C','H','H','H','H'],[c1,c2]+h,[(0,1),(0,2),(0,3),(1,4),(1,5)]

def methane(theta_deg=None, mode='umbrella'):
    """CH4-like. theta = angle of 3 H's from the axis opposite to H1 (tetrahedral: 109.47 from H1)."""
    r=1.09; th=np.radians(109.4712 if theta_deg is None else theta_deg)
    pos=[[0,0,0],[0,0,r]]
    for k in range(3):
        ph=2*np.pi*k/3; pos.append([r*np.sin(th)*np.cos(ph), r*np.sin(th)*np.sin(ph), r*np.cos(th)])
    return ['C','H','H','H','H'],pos,[(0,1),(0,2),(0,3),(0,4)]

def ch2_scissor(hch):
    """CH4 with one H-C-H angle varied (two H in xz plane), other two fixed."""
    r=1.09; a=np.radians(hch/2); b=np.radians(109.4712/2)
    pos=[[0,0,0],[r*np.sin(a),0,r*np.cos(a)],[-r*np.sin(a),0,r*np.cos(a)],[0,r*np.sin(b),-r*np.cos(b)],[0,-r*np.sin(b),-r*np.cos(b)]]
    return ['C','H','H','H','H'],pos,[(0,1),(0,2),(0,3),(0,4)]

def butadiene(phi_deg):
    """C4H6 skeleton, all angles 120, torsion phi about central C2-C3 (180 = s-trans)."""
    r=1.40; rh=1.09
    def place(a,b,c,rr,ang,dih):  # new atom bonded to c, angle (b,c,new), dihedral (a,b,c,new)
        a,b,c=map(np.asarray,(a,b,c)); bc=c-b; bc/=np.linalg.norm(bc)
        n=np.cross(b-a,bc); n/=np.linalg.norm(n); m=np.cross(n,bc)
        ang=np.radians(ang); dih=np.radians(dih)
        d=np.array([-rr*np.cos(ang), rr*np.sin(ang)*np.cos(dih), rr*np.sin(ang)*np.sin(dih)])
        return c + d[0]*bc + d[1]*m + d[2]*n
    C2=np.array([0,0,0.]); C3=np.array([r,0,0.])
    C1=C2+r*np.array([np.cos(np.radians(120)),np.sin(np.radians(120)),0])
    H2=C2+rh*np.array([np.cos(np.radians(240)),np.sin(np.radians(240)),0])
    C4=place(C1,C2,C3,r,120,phi_deg); H3=place(C1,C2,C3,rh,120,phi_deg+180)
    H1a=place(C3,C2,C1,rh,120,0); H1b=place(C3,C2,C1,rh,120,180)
    H4a=place(C2,C3,C4,rh,120,0); H4b=place(C2,C3,C4,rh,120,180)
    sym=['C','C','C','C','H','H','H','H','H','H']
    pos=[C1,C2,C3,C4,H1a,H1b,H2,H3,H4a,H4b]
    bonds=[(0,1),(1,2),(2,3),(0,4),(0,5),(1,6),(2,7),(3,8),(3,9)]
    return sym,pos,bonds
