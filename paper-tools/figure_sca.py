"""Schematic coordinates, not measured activations. Run from the paper directory."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyArrowPatch
from palette import sky,sea,mist,sand,ink
mpl.rcParams.update({'font.size':8.6,'font.family':'DejaVu Sans','pdf.fonttype':42,'text.color':ink,'mathtext.fontset':'dejavusans'})
W,H=453.6,145
fig=plt.figure(figsize=(W/72,H/72))
ax=fig.add_axes([0,0,1,1],xlim=(0,W),ylim=(0,H));ax.axis('off')
def label(x,y,t):ax.text(x,y,t,va='center',ha='center')
def box(x,y,w,h,c,a=1):ax.add_patch(Rectangle((x-w/2,y-h/2),w,h,fc=c,alpha=a,ec='none'))
def arrow(*pts):
 x,y=zip(*pts);ax.plot(x[:-1],y[:-1],color=ink,lw=.8)
 ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=8,color=ink,lw=.8,shrinkA=0,shrinkB=0))
box(226.8,134,453,20,mist)
label(55,134,'Reference names');arrow((106,134),(129,134))
label(212,134,'Gradients of occupation scores');arrow((294,134),(318,134))
label(383,134,r'Leading directions $U$')
arrow((383,124),(383,116),(208,116),(208,106))
box(208,57,157,96,sand,.40)
label(208,96,r'Shared occupation basis $U$')
for y,title,state,vec,c,vals in [
(71,'“Marie Curie”',r'Name state $x_i$',r'$n_i$',sky,[.35,.9,.55,.15,.8,.65,.2,.94,.35,.6,.4,.75,.55,.3,.85,.2,.15,.5,.97,.35]),
(31,'“Physicist”',r'Isolated word $h(v)$',r'$w_v$',sea,[.15,.8,.7,.28,.95,.45,.3,.8,.44,.53,.28,.62,.77,.45,.92,.38,.1,.41,.76,.25])]:
 label(49,y+6,title);label(49,y-6,state);arrow((98,y),(125,y));label(143,y,vec)
 for i,a in enumerate(vals):
  box(158+6*i,y,5.4,16,'white');box(158+6*i,y,5.4,16,c,a)
arrow((287,71),(311,71),(311,83),(333,83))
arrow((287,31),(311,31),(311,67),(333,67))
arrow((311,31),(333,31))
ax.scatter([311],[31],s=8,c=ink,zorder=4)
label(394,84,'Rank candidate words')
label(394,68,r'$(n_i-\bar n_a)^\top w_v$')
label(394,38,r'Replace $k^*$ coordinates')
label(394,22,r'$x^{\prime}=x+U(w_v-U^\top(x-\mu))$')
fig.savefig('figures/sca.pdf')
fig.savefig('figures/sca.png',dpi=180)
