import ctypes as C,numpy as np,sys,json,os
lib=C.CDLL('./oracle.so');fn=lib.grid_oracle_timed
fn.argtypes=[C.c_int64,C.c_void_p,C.c_int,C.c_float,C.c_void_p,C.c_int,C.c_void_p];fn.restype=C.c_double
n,g,alpha=map(float,sys.argv[1:4]);n=int(n);g=int(g);a=np.fromfile('points.f32','<f4');rust=np.fromfile('force.f32','<f4')
out=np.zeros_like(a);times=np.zeros(6,dtype=np.float64)
z=fn(n,a.ctypes.data,g,alpha,out.ctypes.data,len(times),times.ctypes.data)
rz=float(np.fromfile('z.f64','<f8')[0]);delta=out.astype(np.float64)-rust
rms=np.sqrt(np.mean(delta**2));scale=np.sqrt(np.mean(out.astype(np.float64)**2));maxd=np.abs(delta).max()
r={'n':n,'grid':g,'alpha':alpha,'cpp_cold_ms':times[0],'cpp_warm_ms':times[1:].tolist(),'cpp_warm_median_ms':float(np.median(times[1:])),
   'relative_z':abs(z-rz)/abs(z),'max_abs_force':float(maxd),'relative_rms':float(rms/max(scale,1e-15))}
assert r['relative_z']<2e-5
assert maxd<1e-6 and (r['relative_rms']<2e-4 or maxd<1e-9)
if len(sys.argv)>4 and sys.argv[4]=='exact':
    exact=np.fromfile('exact.f32','<f4');ez=float(np.fromfile('exact_z.f64','<f8')[0]);d=exact.astype(np.float64)-rust
    r['vs_exact_relative_z']=abs(ez-rz)/abs(ez)
    r['vs_exact_relative_rms']=float(np.sqrt(np.mean(d*d))/max(np.sqrt(np.mean(exact.astype(np.float64)**2)),1e-15))
print(json.dumps(r))
