"""CPU only. Poll for each completed QA/reference list, then the basis. Never launch a GPU task."""
from pathlib import Path
import json,time,subprocess,os,fcntl,traceback
D=Path(__file__).resolve().parent
os.environ['CUDA_VISIBLE_DEVICES']=''
lock=(D/'read.lock').open('a')
fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
deadline=time.monotonic()+72*3600
blocked=set()
while True:
    complete=0
    for name in ('llama-8b','qwen3-8b','glm4-9b'):
        out=D/name
        qa=D.parent/'qa'/name/'all.json';basis=D.parent/'basis'/name
        if (out/'reading.csv').exists():
            complete+=1;continue
        if name in blocked or not qa.exists() or not (basis/'list.json').exists():continue
        if not json.loads(qa.read_text()).get('ended'):continue
        try:
            for stage,marker in [('probe','probe.json'),('matching','reading.csv')]:
                if (out/marker).exists():continue
                if stage=='matching':
                    p=basis/'industry.pt'
                    if not p.exists() or time.time()-p.stat().st_mtime<8:continue
                print(time.ctime(),name,stage,flush=True)
                subprocess.run(['bash',str(D/'run.sh'),name,stage],cwd=D,check=True)
        except Exception:
            traceback.print_exc();blocked.add(name)
    if complete+len(blocked)==3 or time.monotonic()>deadline:break
    time.sleep(15)
print(time.ctime(),'done',complete,'errors',blocked)
raise SystemExit(0 if complete==3 else 1)
