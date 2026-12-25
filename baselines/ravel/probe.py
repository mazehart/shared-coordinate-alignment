"""Execute the original unprojected RAVEL readout; no RLACE intervention."""
# Upstream: explanare/ravel@e421fc9 (MIT), vendored in third_party/ravel.
from common.paths import THIRD_PARTY, artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import ast,json,csv,sys,time,hashlib
from pathlib import Path
import numpy as np,sklearn
from sklearn.linear_model import SGDClassifier
assert sklearn.__version__=='1.4.2'
here=artifact('lre_six_20261223/probe')
source=THIRD_PARTY/'ravel/src/methods/linear_adversarial_probe.py'
# The published method module imports torch for adversarial erasure, not used
# in this classifier. Execute its actual classifier factory verbatim.
factory,=[node for node in ast.parse(source.read_text()).body if isinstance(node,ast.FunctionDef) and node.name=='init_sgd_classifier']
exec(compile(ast.Module(body=[factory],type_ignores=[]),str(source),'exec'))
print('RAVEL probe',hashlib.sha256(source.read_bytes()).hexdigest(),init_sgd_classifier())
for m in sys.argv[1:]:
 meta=json.loads((here.parent/'inputs'/(m+'.json')).read_text())
 people=json.loads((here.parents[1]/meta['reference_file']).read_text())['people']
 states=here/(m+'.npz')
 while not states.exists():time.sleep(2)
 a=np.load(states);x=a['x'];names=a['names'].tolist()
 assert int(a['layer'])==meta['layer'] and names[:3000]==[p['name'] for p in people]
 with open(m+'_predictions.csv','w') as f, open(m+'_summary.csv','w') as g:
  w=csv.writer(f);s=csv.writer(g)
  w.writerow(['model','attr','seed','index','name','target_idx','pred_idx','target','pred','hit'])
  s.writerow(['model','attr','layer','n_train','vocab','seed0_hits','seed1_hits','seed2_hits','n_test','mean_accuracy'])
  for attr,d in meta['attrs'].items():
   vals=d['values'];ix=[j for j,p in enumerate(people) if p['answers'].get(attr) in vals]
   X_train=x[ix]
   y_train=np.array([vals.index(people[j]['answers'][attr]) for j in ix])
   assert len(set(y_train))==len(vals)
   it=[names.index(n) for n in d['test']]
   assert min(it)>=3000 and len(it)==300
   Y=np.array(d['labels'])
   np.random.seed(0)
   svm=init_sgd_classifier()
   svm.fit(X_train[:], y_train[:])
   pred=svm.predict(x[it])
   assert np.isfinite(svm.coef_).all()
   scores=(pred==Y).reshape(3,100).sum(1)
   for i,(qi,yi,pi) in enumerate(zip(it,Y,pred)):
    w.writerow([m,attr,i//100,i%100,names[qi],yi,pi,vals[yi],vals[pi],int(yi==pi)])
   stats=[m,attr,meta['layer'],len(ix),len(vals),*scores,len(Y),float((pred==Y).mean())]
   s.writerow(stats);f.flush();g.flush();print(*stats,flush=True)
   np.savez(here/(m+'_'+attr+'_classifier.npz'),coef=svm.coef_,intercept=svm.intercept_,values=vals,classes=svm.classes_)
