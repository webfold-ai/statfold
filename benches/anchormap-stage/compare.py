import ctypes as C, numpy as np, os
os.environ['OMP_NUM_THREADS']='1'
lib=C.CDLL('./oracle.so');ptr=lambda a:C.c_void_p(a.ctypes.data)
n,d,k,kk=128,8,30,15
f=lambda p:np.fromfile(p+'.f32','<f4')
i=lambda p:np.fromfile(p+'.i64','<i8')
y=f('initial');dist=f('dist');idx=i('idx')
def compare(name,a):
 b=f(name); mx=np.abs(a-b).max(); rms=np.sqrt(np.mean((a-b)**2)); print(f'{name}: max_abs={mx:.9g} rms={rms:.9g}');return mx
p=np.empty_like(dist);w=np.empty_like(dist)
lib.an_perplexity_rows(C.c_int64(n),k,ptr(dist),C.c_double(10),ptr(p),1)
lib.an_fuzzy_rows(C.c_int64(n),k,ptr(dist),kk,ptr(w),1)
assert compare('perp',p)/p.max()<1e-5
assert compare('fuzzy',w)<1e-5
rp=np.zeros(n+1,np.int64);col=np.empty(2*n*k,np.int32);val=np.empty(2*n*k,np.float32);ei=np.empty(2*n*k,np.int32);weights=f('perp').astype(np.float64)
lib.an_sym_blend.restype=C.c_int64
cnt=lib.an_sym_blend(C.c_int64(n),k,ptr(idx),ptr(weights),C.c_double(.5),ptr(rp),ptr(col),ptr(val),ptr(ei),1)
col=col[:cnt].copy();val=val[:cnt].copy();assert np.array_equal(rp,i('rowptr'));assert np.array_equal(col,i('col'));assert compare('val',val)<1e-5;print('CSR exact edges',cnt)
# Match Rust's normalization in sequential f32 order, avoiding numpy reduction re-association.
sum_=np.float32(0)
for v in val:sum_+=v
val/=sum_
a=np.empty_like(y);r=np.empty_like(y)
lib.oracle_attr(C.c_int64(n),ptr(y),ptr(rp),ptr(col),ptr(val),C.c_float(1.),ptr(a))
lib.oracle_rep.restype=C.c_double
z=lib.oracle_rep(C.c_int64(n),ptr(y),C.c_float(1.),ptr(r))
assert compare('attr',a)<1e-6
assert compare('rep',r)<1e-6
assert compare('z',np.array([z],np.float32))<.01
pts=i('pts');lm=i('lm');b=f('target');g=np.empty_like(y)
lib.oracle_lmc.restype=C.c_double
corr=lib.oracle_lmc(C.c_int64(n),ptr(y),C.c_int64(len(pts)),len(lm),ptr(pts),ptr(lm),ptr(b),ptr(g))
assert compare('lmc',g)<1e-6
assert compare('corr',np.array([corr],np.float32))<1e-5
u=np.zeros_like(y);gains=np.ones_like(y);y=y.copy()
lib.oracle_step(C.c_int64(n),ptr(y),ptr(u),ptr(gains),ptr(a),ptr(r),ptr(g),C.c_float(1.1),C.c_float(.8),C.c_float(50))
assert compare('step-y',y)<1e-5
assert compare('step-u',u)<1e-5
assert compare('step-g',gains)<1e-5
print('All 10 stage output gates pass')
