"""Run all declared second-cohort comparator fits, then score independently."""
import json,os,subprocess,sys,time
from pathlib import Path
root=Path.cwd()
env=dict(os.environ,PYTHONPATH=str(root/"site"))
for dataset,n,d in [("wine178",178,13),("hierarchy512",512,50)]:
    for method in ("pca","tsne-default","tsne-shared","anchor"):
        out=root/"runs"/dataset/method
        out.mkdir(parents=True,exist_ok=False)
        fixture=root/"second-cohorts"/dataset/"fixture"
        cmd=["taskset","-c","2",sys.executable,str(root/"baseline.py"),str(fixture),str(out),method,"--n",str(n),"--d",str(d),"--repeats","5"]
        t=time.perf_counter();result=subprocess.run(cmd,env=env,text=True,capture_output=True);wall=time.perf_counter()-t
        (out/"stdout.txt").write_text(result.stdout);(out/"stderr.txt").write_text(result.stderr)
        receipt={"dataset":dataset,"method":method,"process_wall_s":wall,"exit_code":result.returncode}
        if result.returncode==0:
            receipt.update(json.loads(result.stdout.splitlines()[-1]))
        (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print(json.dumps(receipt),flush=True)
