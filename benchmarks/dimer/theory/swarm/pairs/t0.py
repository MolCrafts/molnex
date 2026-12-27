import time
from pobj import *
# sanity: He, H2 vs earlier FSGO numbers; gradient check
m = Model([{'t':'S','c':[0,0,0.],'a':0.7}], [{0:1.0}])
print('He', optimise(m, [2.], [[0,0,0.]])[0], '(-2.30099)')
Rs = [[0,0,-.737],[0,0,.737]]
m = Model([{'t':'S','c':[0,0,0.1],'a':0.4}], [{0:1.0}])
print('H2 FSGO', optimise(m, [1.,1.], Rs)[0], '(-0.9559)')
# H2 with s + p-lobes at each H? two-centre object: s near each H
m = Model([{'t':'S','c':[0,0,-.5],'a':0.4},{'t':'S','c':[0,0,.5],'a':0.4}], [{0:1.0,1:1.0}])
e,x,r = optimise(m, [1.,1.], Rs); print('H2 two-lobe object', e, r.nit)
m = Model([{'t':'S','c':[0,0,0.],'a':0.4},{'t':'P','at':0,'a':0.5,'u':[0,0,1.]}], [{0:1.0,1:0.3}])
t=time.time(); e,x,r = optimise(m, [2.,1.], Rs); print('HeH+ s+p object', e, x, r.nit, time.time()-t)
from autograd import grad
g = grad(lambda x: m.energy(x, onp.array([2.,1.]), onp.array(Rs)))
x1 = x + 0.05*onp.random.RandomState(0).randn(len(x)); ga = g(x1); h=1e-5
gn = onp.array([(m.energy(x1+h*e_, onp.array([2.,1.]), onp.array(Rs))-m.energy(x1-h*e_, onp.array([2.,1.]), onp.array(Rs)))/(2*h) for e_ in onp.eye(len(x))])
print('grad check', onp.abs(ga-gn).max())
