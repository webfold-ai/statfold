# Independent NumPy 2.3.5 seeds + original portable C++ E-means kernel.
import numpy as np, ctypes as C
lib=C.CDLL('./emeans.so');ptr=lambda a:C.c_void_p(a.ctypes.data)
n,d,k,epochs,batch=37,5,7,3,16
x=np.array([((i*73+j*31+i*j*7)%257-128)/41 for i in range(n) for j in range(d)],np.float32).reshape(n,d)
rows=np.array([(i*13+i//7)%n for i in range(61)],np.int64)
print('#[cfg(test)] mod numpy_emeans_oracle { use super::*; #[test] fn exact_cpp_seeded_centres(){')
print('let x:Vec<f32>=(0..37).flat_map(|i|(0..5).map(move|j|(((i*73+j*31+i*j*7)%257) as f32-128.)/41.)).collect(); let rows:Vec<usize>=(0..61).map(|i|(i*13+i/7)%37).collect();')
for s in (0,20261228,4294967313):
 for repeat in (False,True):
  r=np.random.default_rng(s);src=x[rows] if repeat else x; nr=len(src)
  first=r.permutation(nr); perms=np.stack([r.permutation(nr)for _ in range(epochs)]).astype(np.int64)
  center=src[first[:k]].copy();N=np.full(k,1e-10,np.float32);S=(center*N[:,None]).astype(np.float32)
  lib.an_emeans_epochs(ptr(x),C.c_int64(n),d,ptr(rows)if repeat else None,C.c_int64(nr),ptr(perms),epochs,batch,ptr(center),ptr(N),ptr(S),k,1)
  lab=np.empty(nr,np.int64);lib.an_assign(ptr(src),C.c_int64(nr),d,ptr(center),k,ptr(lab),1)
  counts=np.bincount(lab,minlength=k);assert np.all(counts>0),(s,repeat,counts)
  sm=np.empty((k,d),np.float64);cc=np.empty(k,np.float64)
  lib.an_group_sums(ptr(x),C.c_int64(nr),d,ptr(rows)if repeat else None,ptr(lab),k,ptr(sm),ptr(cc))
  ref=(sm/np.maximum(counts,1)[:,None]).astype(np.float32)
  call=f'emeans_numpy_repeated(&x,37,5,&rows,7,3,16,{s})' if repeat else f'emeans_numpy(&x,37,5,7,3,16,{s})'
  print(f'let c={call}.unwrap(); assert_eq!(c.assignment,vec!{lab.tolist()}); assert_eq!(c.counts,vec!{counts.tolist()}); assert_eq!(c.values.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),vec!{ref.view(np.uint32).ravel().tolist()});')
print('}}')
