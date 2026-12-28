import ctypes as C, numpy as np
lib=C.CDLL('./bank_oracle.so');ptr=lambda a:C.c_void_p(a.ctypes.data);f=lambda s:np.fromfile(s+'.f32','<f4');i=lambda s:np.fromfile(s+'.i32','<i4')
x=f('bank-x'); groups=i('bank-groups'); geo=f('bank-geo');lm=i('bank-lm')
for name,w in [('bank-plain',0.),('bank-georank',.07)]:
 out=np.empty(97*31,np.float32);ids=np.empty(31,np.int32);lib.bank_ref(C.c_int64(97),8,31,ptr(x),C.c_uint64(42),ptr(groups),5,ptr(geo),C.c_float(w),ptr(ids),ptr(out));assert np.array_equal(lm,ids);ref=f(name);err=np.max(np.abs(out-ref));print(name,'max',err,'RMS',np.sqrt(np.mean((out-ref)**2)),'exact',np.array_equal(out,ref));assert err<1e-6
