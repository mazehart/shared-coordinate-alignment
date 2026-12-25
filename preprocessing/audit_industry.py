"""Run in runs/industry_7/qa or locally under 人物构造/Industry/qa with synced answers."""
from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
from collections import Counter
import json
D=artifact('industry_7/qa')
def clean(s):return s.split('\n')[0].strip().rstrip('.').split('. ')[0].split('  ')[0].strip()
for model in ['llama-8b','qwen3-8b','glm4-9b']:
 f=D/model/'all.json'
 if not f.exists(): continue
 d=json.loads(f.read_text()); ans=d['answers']; names=list(ans)
 assert len(ans)<=3294 and (len(ans)==3294)==d['ended']
 opts=d['facts']['industry']['wordings']; options=[w.split(': ')[1][:-1].split(', ') for w in opts]; assert options[0]==options[1][::-1] and len(set(options[0]))==27
 key=str.lower if model.startswith('glm') else str
 datasets=D.parents[1]/'lre_six_20261223'/'inputs'/(model+'.json')
 if datasets.exists():
  meta=json.loads(datasets.read_text());ref=json.loads((D.parents[1]/meta['reference_file']).read_text())['people']
  order=[r['name'] for r in ref]+list(dict.fromkeys(meta['attrs']['domain']['test']))
  assert names==order[:len(names)]
 pairs=[tuple(map(clean,ans[n]['industry'])) for n in names[:3000]]
 counts=Counter(v for v,t in pairs if v and key(v)==key(t) for v in [key(v)])
 print(model,'progress',len(names),'ended',d['ended'],'reference_n',len(pairs),'first_nonempty',sum(bool(v) for v,t in pairs),'agree_n',sum(counts.values()),'labels_n>=20',{v:n for v,n in counts.most_common() if n>=20})
