from mols import *
onp.set_printoptions(precision=3, suppress=True, linewidth=200)
import sys
level, core = sys.argv[1], int(sys.argv[2])
Zs=[8.,1,1]; q=onp.array([0.947*A2B, onp.radians(105.)]); Rs=onp.array(g_h2o(q))
m=hydride_model(8,Rs[1:],[unit([0.8,0,-0.6]),unit([-0.8,0,-0.6])],level,core)
e,x,r=optimise(m,Zs,Rs)
print(e, r.message, r.nit); g=r.jac
c,a,C=m.build(x); print('centres\n',onp.array(c)); print('exps',onp.array(a)); print('C\n',onp.array(C)); print('grad',g)
S=prim_integrals(c,a,onp.array(Zs),Rs,eri=False)[0]; So=C@S@C.T; d=onp.sqrt(onp.diag(So)); print('orbital overlap eig', onp.linalg.eigvalsh(So/onp.outer(d,d)))
