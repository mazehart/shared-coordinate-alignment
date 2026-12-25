"""Conceptual example. Highlighted slots indicate positions, not measured values."""
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from palette import sky, sea, sand, mist, ink

W, H = 6.3 * 72, 126
C = W/2
mpl.rcParams.update({'font.size':8.6,'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':ink})
fig=plt.figure(figsize=(W/72,H/72))
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,H))
ax.set_axis_off()
def label(x,y,text):
    ax.text(x,y,text,ha='center',va='center')
def bar(x,y,w,h,color):
    ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=color,ec='none'))
def arrow(x,y,u,v):
    ax.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',color=ink,
                  mutation_scale=8,shrinkA=0,shrinkB=0,lw=.85))
from matplotlib import _mathtext
label(C,89,'Shared occupation basis')
bar(C,33,320,17,mist)
label(C,33,'Q: “Which broader field does this person work in?”')
label(C,10,'A: “Science & Technology”')
for sign,source,description,variable,color in [
        (-1,'Marie Curie','Name\nrepresentation','n',sky),
        (1,'Physicist','Concept\nrepresentation','w',sea)]:
    x = C + sign*106
    label(C+sign*189,96,f'“{source}”')
    arrow(C+sign*153,96,C+sign*142,96)
    arrow(x,83,x,74)
    arrow(x,53,x,42)
    bar(x,63,99,16,sand)
    label(x,63,r'Original $n$' if sign<0 else r'Replace $n$ with $w$')
    for i,sub in enumerate(('1','2',None,'k')):
        p=x+(i-1.5)*17
        if sub:
            bar(p,96,15,17,color)
            label(p,96,'$'+variable+'_'+sub+'$')
        else:
            label(p,96,'⋯')
    label(x+sign*7,116,description.replace('\n',' '))
for sign in (-1,1):
    ax.plot([C+sign*47,C+sign*56.5],[63,63],color=ink,lw=.6,ls=(0,(2,2)))
dest=Path(__file__).resolve().parent/'figures'
shrink=_mathtext.SHRINK_FACTOR
try:
    _mathtext.SHRINK_FACTOR=1.0
    label(C,96,r'$U = [u_1, u_2, \ldots, u_k]$')
    ax.texts[-1].remove()
    bar(C,63,94,36,'#f8f5ef')
    ax.plot([C-44,C-44,C+44],[78,48,48],color='#ad9f85',lw=.45)
    xs=[C-39+i*11 for i in range(8)]
    for y,c,style,fill in [([88,99,91,105,96,87,102,93],ink,'-',sky),
                            ([86,97,93,103,94,89,100,91],'#238d96','--',sea)]:
        ax.plot(xs,[63+(v-94)*1.25 for v in y],ls=style,lw=1.05,color=c,marker='o',ms=2.6,mfc=fill,mew=.4)
    fig.savefig(dest/'overview.pdf')
finally:
    _mathtext.SHRINK_FACTOR=shrink
