import csv
import statistics as st
from pathlib import Path
base=Path(__file__).resolve().parent
def read(f):
 with (base/f).open() as h:return list(csv.DictReader(h))
runs=read('paired_metrics_seed.csv')
ctrl=read('measures.csv')
lines=[]
for i,(m,n) in enumerate(zip(('llama-8b','qwen3-8b','glm4-9b'),('Llama','Qwen','GLM'))):
 for k in (5,20,50):
  r=[x for x in runs if x['model']==m and x['k']==str(k)]
  def fmt(t):
   if not all(x[t] for x in r):return r'\textit{TBD}'
   a=[st.mean(100*float(x[t]) for x in r if int(x['seed'])==seed) for seed in range(3)]
   return f'${st.mean(a):.1f}\\pm{st.stdev(a):.1f}$'
  def control(prefix):
   vals=[float(x['mean']) for x in ctrl if x['model']==m and x['source']==prefix+str(k)]
   assert len(vals)==6
   return f'{st.mean(vals):.3f}'
  row=[n if k==5 else '',str(k),f"{st.mean(float(x['R']) for x in r):.3f}",control('random'),control('variance')]+[fmt(t) for t in ['reset','insert','hit','change']]
  lines.append((r'\rowcolor{sandlight}' if k==20 else '')+' & '.join(row)+r'\\')
 if i<2:lines.append(r'\midrule')
(base/'seed_rows.tex').write_text('\n'.join(lines)+'\n')
