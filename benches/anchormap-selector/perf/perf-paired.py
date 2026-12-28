import os,subprocess,statistics,json,time,hashlib
try:
    cpus=os.sched_getaffinity(0)
    print('available affinity',sorted(cpus))
except OSError as e:print(e)
for case in [('2048','1','normal','6','2','20000'),('2048','1','normal','6','-2','20000'),('2048','1','outliers','6','-2','20000'),('8192','4','normal','6','2','20000')]:
    data={a:[] for a in ['perf-base','perf-new']};cold={a:[] for a in data};wall={a:[] for a in data};digests=set()
    for i in range(8):
        for arm in (('perf-base','perf-new') if i%2==0 else ('perf-new','perf-base')):
            start=time.perf_counter()
            lines=subprocess.check_output([os.path.abspath(f'{arm}/target/release/examples/anchormap_selector_bench'),*case],cwd=f'{arm}-run',text=True).splitlines()
            wall[arm].append((time.perf_counter()-start)*1000)
            fit=[float(line.split()[0].split('=')[1]) for line in lines]
            cold[arm].append(fit[0]);data[arm].append(statistics.median(fit[1:]))
            digests.add(tuple(hashlib.sha256(open(f'{arm}-run/{p}','rb').read()).hexdigest() for p in ['force.f32','z.f64','modes.txt']))
    assert len(digests)==1
    print(json.dumps({'case':case,'warm_samples_ms':data,'warm_ms':{a:statistics.median(v) for a,v in data.items()},
        'cold_ms':{a:statistics.median(v) for a,v in cold.items()},'wall_six_calls_ms':{a:statistics.median(v) for a,v in wall.items()},'digests':next(iter(digests))}),flush=True)
