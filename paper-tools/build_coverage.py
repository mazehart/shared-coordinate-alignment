import csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
B=D.parent/'LRE六属性'
r={(x['model'],x['attribute'],int(x['seed'])):x for x in csv.DictReader((B/'selection_v1/coverage.csv').open())}
rows=[];lines=[]
for m,title in [('llama-8b','Llama'),('qwen3-8b','Qwen'),('glm4-9b','GLM')]:
 data=json.loads((B/'full_read_v1'/(m+'.json')).read_text())
 if lines:lines.append(r'\midrule')
 for i,(a,label) in enumerate(zip(['country','city','continent','occupation','domain','gender'],['Birth country','Birth city','Birth continent','Occupation','Occ. domain','Gender'])):
  z=data[a];fit=set(z['values'][:z['fit_count']])
  row=[title,label,len(fit)]
  for s in range(3):
   test=set(filter(None,z['labels'][s*100:s*100+100]))
   inc,out=len(test&fit),len(test-fit)
   check=r[m,a,s]
   assert inc==int(check['fit_classes']) and inc+out==int(check['classes'])
   row.extend([inc,out])
  rows.append(row)
  lines.append(' & '.join([r'\multirow{6}{*}{\textbf{'+title+'}}' if not i else '',label,r'\cellcolor{sandlight}'+str(len(fit)),*map(str,row[3:])])+r'\\')
(D/'coverage_rows.tex').write_text('\n'.join(lines)+'\n')
with (D/'category_coverage.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow('model attribute train_classes seed0_in seed0_out seed1_in seed1_out seed2_in seed2_out'.split());w.writerows(rows)
compact=[]
for label in dict.fromkeys(row[1] for row in rows):
 group=[row for row in rows if row[1]==label]
 assert len(group)==3
 cells=[label]
 for s in range(3):
  inside,outside=[sum(row[j] for row in group) for j in (3+2*s,4+2*s)]
  cells.extend([str(inside),r'\cellcolor{sandlight}'+str(outside)])
 compact.append(' & '.join(cells)+r'\\')
(D/'coverage_compact.tex').write_text('\n'.join(compact)+'\n')
