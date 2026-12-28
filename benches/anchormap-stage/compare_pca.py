import numpy as np
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
for n,d,dim,name in [(17,300,256,'dual'),(37,12,5,'cov')]:
 x=np.fromfile(f'pca-{name}-x.f32','<f4').reshape(n,d);native=np.fromfile(f'pca-{name}-out.f32','<f4').reshape(n,-1);xc=(x-x.mean(0)).astype(np.float32)
 if n<d:
  K=xc@xc.T;v,u=eigh(K.astype(np.float64));idx=np.argsort(-v)[:min(dim,n)];v,u=v[idx],u[:,idx];sgn=np.sign(u[np.abs(u).argmax(0),np.arange(u.shape[1])]);ref=(u*sgn*np.sqrt(np.maximum(v,0))).astype(np.float32)
 else:
  C=(xc.T@xc).astype(np.float64);v,u=eigh(C);idx=np.argsort(-v)[:dim];u=u[:,idx];sgn=np.sign(u[np.abs(u).argmax(0),np.arange(u.shape[1])]);ref=(xc@(u*sgn).astype(np.float32)).astype(np.float32)
 er=np.max(np.abs(cdist(ref,ref)-cdist(native,native)));ev=np.max(np.abs(np.sum(ref.astype(np.float64)**2,axis=0)-np.sum(native.astype(np.float64)**2,axis=0)));print(name,'pair distance max',er,'axis energy max',ev)
 assert er<2e-4 and ev<2e-3
