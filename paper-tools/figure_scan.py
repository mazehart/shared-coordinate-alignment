import palette
import csv,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

with open('factual_layers.csv',encoding='utf-8-sig') as f: data=list(csv.reader(f))[1:]
import numpy as np

fig,axs=plt.subplots(1,3,figsize=(13,3.35),squeeze=False,sharey=True)
for j,(m,l,n) in enumerate([('llama-8b',8,32),('qwen3-8b',13,36),('glm4-9b',15,40)]):
  for i,k in enumerate(['事实']):
   a=axs[i,j]
   u,v,b=np.array([r[4:7] for r in data if r[:2]==[m,k]],float).T
   x=np.arange(1,len(u)+1)
   a.axvspan(n//4,3*n//4,color=palette.mist)
   a.axvline(l,ls=':',color=palette.ink,lw=1.7,label='Main layer')
   a.plot(x,b,'--',color=palette.sand,lw=1.7,label='Complement')
   a.plot(x,v,color=palette.sea,lw=2,label='Matched random')
   a.plot(x,u,color=palette.ink,lw=2.3,label='Identity removed')
   lo,hi=u[l-1],v[l-1]
   a.set_ylim(.06,1.07)
   for val,col in [(lo,palette.ink),(hi,palette.sea)]:
    a.scatter(l,val,s=95,facecolor='white',edgecolor=col,lw=2,zorder=4)
    a.annotate(f'{val:.3f}',(l,val),xytext=((-10,5) if val==hi else (10,-8)),textcoords='offset points',ha='right' if val==hi else 'left',va='center',fontsize=10,color=palette.ink,weight='bold',bbox=dict(fc='white',ec='none',pad=0.7,alpha=.9))
   a.set_title((['Llama 3.1 8B','Qwen3 8B','GLM-4 9B'][j]+'   |   ' if not i else '')+f'L{l}   /   min L{np.argmin(u)+1}',fontsize=12,color=palette.ink,weight='bold')
   a.set_xticks([1,l,n//2,3*n//4,len(u)]);a.grid(axis='y',color='#dce5e8');a.spines[['right','top','left']].set_visible(False);a.tick_params(length=0,pad=5)
   if not j:a.set_ylabel('Probability ratio',weight='bold')
   a.set_xlabel('Layer')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='lower center',ncol=5,frameon=False)
fig.tight_layout(rect=[0,.11,1,1])
fig.savefig('figures/factual_layers.pdf')
fig.savefig('factual_layers.png',dpi=150)
