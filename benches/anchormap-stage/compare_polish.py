import ctypes as C, numpy as np
lib=C.CDLL('./polish_oracle.so');ptr=lambda a:C.c_void_p(a.ctypes.data);f=lambda s:np.fromfile(s+'.f32','<f4')
angles=np.array([0.,.48,.79,1.22],np.float32)
for d in (8,64):
 x=f(f'polish-x-{d}');y=f(f'polish-y-{d}');out=f(f'polish-out-{d}');lib.polish_ref(ptr(x),C.c_int64(97),d,ptr(y),15,512,8,4,ptr(angles),C.c_float(.7),C.c_float(.08),C.c_float(1.5),8,1,C.c_float(1.))
 delta=y-out;print('d',d,'max',np.max(np.abs(delta)),'rms',np.sqrt(np.mean(delta**2)),'exact',np.array_equal(y,out));assert np.max(np.abs(delta))<1e-4
