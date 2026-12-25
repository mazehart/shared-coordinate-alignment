from pathlib import Path
import csv,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from palette import *
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
root=Path(__file__).parent
def read(f):
 with (root/f).open() as fd:return list(csv.DictReader(fd))
models=['llama-8b','qwen3-8b','glm4-9b']
short=['Llama','Qwen','GLM']
attrs='country city continent occupation industry domain gender'.split()
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':ink,'axes.linewidth':.6})

widths={(r['model'],r['attribute']):int(r['k_selected']) for r in read('sca_k.csv')}
data={}
all_rows=read('direct_data/replicated_20261225/interference.csv')
for m in models:
 per={}
 rows=[r for r in all_rows if r['model']==m]
 assert len(rows)==147
 for r in rows:
  a,b=r['source'],r['question']
  assert r['n']=='100' and int(r['k'])==widths[m,a]
  h,n=int(r['hits']),int(r['trials'])
  assert n+100==int(r['all_trials']) and 0<=h<=n
  assert abs(float(r['pct'])-100*h/n)<1e-7
  per.setdefault((a,b),[]).append(100*(h if a==b else n-h)/n)
 assert len(per)==49 and all(len(x)==3 for x in per.values())
 for (a,b),v in per.items():data[m,a,b]=st.mean(v)
def save(fig,name):
 fig.savefig(root/'figures'/f'{name}.pdf',bbox_inches='tight',pad_inches=.025)
 plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(5.85,1.72),gridspec_kw={'wspace':.09})
for k,(ax,m) in enumerate(zip(axs,models)):
 ax.set(xlim=(0,7),ylim=(7,0))
 ax.axis('off')
 ax.text(3.5,-.97,short[k],ha='center',weight='bold',fontsize=9)
 for i,a in enumerate(attrs):
  ax.text(i+.5,-.3,str(i+1),ha='center',weight='bold',fontsize=7.4)
  if not k:ax.text(-.15,i+.5,str(i+1)+'  '+['Country','City','Continent','Job','Industry','Domain','Gender'][i],ha='right',va='center',size=7.7)
  for j,b in enumerate(attrs):
   v=data[m,a,b]
   color=LinearSegmentedColormap.from_list('shade',[mist,sea if i==j else sand])(v/100.)
   ax.add_patch(Rectangle((j+.025,i+.035),.95,.93,facecolor=color,edgecolor=ink if i==j else 'none',lw=.55))
   ax.text(j+.5,i+.51,f'{v:.0f}',ha='center',va='center',size=7.1,weight='bold' if i==j else 'normal')
save(fig,'interference_selected')
