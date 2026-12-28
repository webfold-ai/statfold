import subprocess,statistics,hashlib,time,json
n='1797';d='64';fixture='/tmp/dr-incumbents/cohorts/digits/fixture/x.f32'
warm={'base':[],'candidate':[]};cold={a:[] for a in warm};wall={a:[] for a in warm};receipts=set()
for i in range(4):
    for arm in (('base','candidate') if i%2==0 else ('candidate','base')):
        t=time.perf_counter()
        out=subprocess.check_output(['taskset','-c','7',f'{arm}/target/release/examples/anchormap_selected_h2h',fixture,n,d,f'{arm}/digits-paired.f32','2'],text=True).splitlines()
        wall[arm].append((time.perf_counter()-t)*1000)
        ms=[float(line.split()[1].split('=')[1]) for line in out]
        cold[arm].append(ms[0]);warm[arm].append(ms[1]);receipts.update(' '.join(line.split()[2:]) for line in out)
    assert open('base/digits-paired.f32','rb').read()==open('candidate/digits-paired.f32','rb').read()
assert len(receipts)==1
print(json.dumps({'warm_samples_ms':warm,'warm_median_ms':{a:statistics.median(v) for a,v in warm.items()},'cold_median_ms':{a:statistics.median(v) for a,v in cold.items()},'wall_two_fits_ms':{a:statistics.median(v) for a,v in wall.items()},'mode':next(iter(receipts)),'sha':hashlib.sha256(open('candidate/digits-paired.f32','rb').read()).hexdigest()}),flush=True)
