import ctypes as C
import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
f=lambda s:np.fromfile(s,'<f4');d=lambda s:np.fromfile(s,'<f8');i=lambda s:np.fromfile(s,'<i8')
n,D,k=37,5,12;x=f('x.f32').reshape(n,D);c=f('centres.f32').reshape(k,D);ds=d('ds.f64').reshape(k,k);y=d('mds.f64').reshape(k,2)
lib=C.CDLL('./emeans.so');ptr=lambda a:C.c_void_p(a.ctypes.data)
first=i('first.i64');perms=i('perms.i64');center=x[first[:k]].copy();N=np.full(k,1e-10,np.float32);S=(center*N[:,None]).astype(np.float32)
lib.an_emeans_epochs(ptr(x),C.c_int64(n),D,None,C.c_int64(n),ptr(perms),3,16,ptr(center),ptr(N),ptr(S),k,1)
labels=np.empty(n,np.int64);lib.an_assign(ptr(x),C.c_int64(n),D,ptr(center),k,ptr(labels),1)
cnt=np.bincount(labels,minlength=k)
if (cnt==0).any():
 err=((x-center[labels])**2).sum(1);empty=np.flatnonzero(cnt==0);center[empty]=x[np.argsort(-err)[:len(empty)]]
 lib.an_assign(ptr(x),C.c_int64(n),D,ptr(center),k,ptr(labels),1);cnt=np.bincount(labels,minlength=k)
sm=np.empty((k,D),np.float64);cc=np.empty(k,np.float64);lib.an_group_sums(ptr(x),C.c_int64(n),D,None,ptr(labels),k,ptr(sm),ptr(cc));ref=(sm/np.maximum(cnt,1)[:,None]).astype(np.float32)
assert np.array_equal(labels,i('assign.i64'));assert np.array_equal(cnt,i('counts.i64'));assert np.array_equal(c,ref);print('Emeans exact labels',len(labels),'centres',c.size,'counts',len(cnt))
d2=ds**2;B=-0.5*(d2-d2.mean(0)-d2.mean(1)[:,None]+d2.mean());v,u=eigh(B,subset_by_index=[k-2,k-1]);ref=u*np.sqrt(np.maximum(v,0));err=np.max(np.abs(cdist(ref,ref)-cdist(y,y)));print('MDS pair-distance max',err);assert err<1e-8
for arm in range(3):
 w=d(f'w{arm}.f64');W=np.outer(w,w);W/=W.mean();np.fill_diagonal(W,0);live=W.sum(1)>0;z=y.copy();dd=ds.copy()
 if not live.all() and live.sum()>2:
  ix=np.flatnonzero(live);W=W[np.ix_(ix,ix)];dd=dd[np.ix_(ix,ix)];z=z[ix]
 V=-W.copy();np.fill_diagonal(V,W.sum(1));J=np.ones_like(V)/len(V);Vp=np.linalg.pinv(V+J)-J;floor=1e-6*dd.mean()
 for _ in range(30):
  diff=z[:,None,:]-z[None,:,:];coef=W*dd/np.maximum(cdist(z,z),floor);z=Vp@np.sum(coef[:,:,None]*diff,axis=1)
 if not live.all() and live.sum()>2:
  out=np.zeros_like(y);out[ix]=z;z=out
 native=d(f'sm{arm}.f64').reshape(k,2);err=np.max(np.abs(native-z));print('SMACOF arm',arm,'max',err,'rms',np.sqrt(np.mean((native-z)**2)));assert err<1e-8
lab=i('assign.i64');nb=np.argsort(cdist(c,c),1)[:,:7];dx=c[nb]-c[:,None];dy=y[nb]-y[:,None];dxt=dx.transpose(0,2,1);K=dx@dxt;lam=.01*np.trace(K,axis1=1,axis2=2)[:,None,None]/D+1e-6;A=dxt@np.linalg.solve(K+lam*np.eye(7)[None],dy)
ref=np.array([(x[q]-c[lab[q]])@A[lab[q]] for q in range(n)],np.float32);native=f('offset.f32').reshape(n,2);err=np.max(np.abs(native-ref));print('local offset max',err);assert err<1e-4

