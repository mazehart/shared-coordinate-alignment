"""Turn Industry QA into a list matching the existing six-attribute split."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
import csv,json,sys,time,re
from collections import Counter
BASE=artifact('industry_7/basis')
RUNS=BASE.parents[1]
def load(p):return json.loads(p.read_text())
def write(p,data):
 tmp=p.with_suffix('.tmp')
 tmp.write_text(json.dumps(data,ensure_ascii=False))
 tmp.replace(p)
def prepare(m):
 file=BASE.parent/'qa'/m/'all.json'
 while not file.exists() or not load(file)['ended']:
  time.sleep(2)
 qa=load(file)
 meta=load(RUNS/'lre_six_20261223'/'inputs'/(m+'.json'))
 src=load(RUNS/meta['reference_file'])
 test=meta['attrs']['domain']['test']
 assert len(test)==300 and len(set(test))==294
 refs=[p['name'] for p in src['people']]
 assert len(refs)==3000 and set(refs).isdisjoint(test)
 assert set(qa['answers'])==set(test+refs) and qa['model']==m
 attrs=qa['facts']['industry']
 clean=lambda s:re.split(r'\. |  ',s)[0].strip().rstrip('.').strip()
 key=str.lower if m=='glm4-9b' else str
 spell=Counter(clean(t) for n in refs for t in qa['answers'][n]['industry'] if clean(t))
 canonical={}
 for x,c in spell.most_common():canonical.setdefault(key(x),x)
 for p in src['people']:
  x,y=map(clean,qa['answers'][p['name']]['industry'])
  p['answers']['industry']=canonical[key(x)] if x and key(x)==key(y) else None
 c=Counter(p['answers']['industry'] for p in src['people'] if p['answers']['industry'])
 values=sorted(x for x in c if c[x]>=20)
 assert len(values)>=2,c
 src['attrs']['industry']=dict(wording=attrs['wordings'][0],how=attrs['how'],values=values)
 src['industry_reference_counts']=dict(c)
 src['industry_note']='Two-wording agreement and >=20 reference names. For GLM choose case from the reference pool only.'
 target=BASE/m;target.mkdir(exist_ok=True)
 write(target/'plan.json',dict(model=m,seeds=[test[i:i+100] for i in range(0,300,100)],layer=meta['layer'],new=list(dict.fromkeys(test))))
 write(target/'list.json',src)
 print(m,len(values),values,sum(c[x] for x in values),flush=True)
if __name__=='__main__':prepare(sys.argv[1])
