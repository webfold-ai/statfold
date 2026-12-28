import ctypes as C, numpy as np,sys,json
n,reps,r0,exact=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4])
lib=C.CDLL('./oracle.so');fn=lib.selector_oracle
fn.argtypes=[C.c_int64,C.c_void_p,C.c_float,C.c_int,C.c_int,C.c_float,C.c_float,C.c_float,C.c_int,C.c_float,C.c_void_p,C.c_int,C.c_void_p,C.c_void_p];fn.restype=C.c_double
a=np.fromfile('points.f32','<f4');rust=np.fromfile('force.f32','<f4')
cpp=np.zeros_like(a);modes=np.zeros((reps,4),np.int32);times=np.zeros(reps,np.float64)
z=fn(n,a.ctypes.data,1.5,2048,exact,r0,6.,2.,1,1.,cpp.ctypes.data,reps,modes.ctypes.data,times.ctypes.data)
rz=float(np.fromfile('z.f64','<f8')[0]);d=cpp.astype(np.float64)-rust
rmodes=np.loadtxt('modes.txt',dtype=int).reshape(reps,4)
result={'mode':modes.tolist(),'cpp_step_ms':times.tolist(),'relative_z':abs(z-rz)/abs(z),'max_abs_force':float(np.max(np.abs(d))),
    'relative_rms':float(np.sqrt(np.mean(d*d))/max(np.sqrt(np.mean(cpp.astype(np.float64)**2)),1e-15))}
print(json.dumps(result));assert np.array_equal(rmodes,modes);assert result['relative_z']<3e-5 and result['max_abs_force']<2e-6
assert result['relative_rms']<5e-4 or result['max_abs_force']<1e-9
