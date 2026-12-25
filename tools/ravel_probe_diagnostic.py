"""Execute the original unprojected RAVEL readout; no RLACE intervention."""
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
with open('diagnostic.csv','w') as f:
 writer=csv.writer(f);writer.writerow(['model','attr','layer','n_train','vocab','dim','input','seed0_hits','seed1_hits','seed2_hits','probe_pct','n_place','relative_error'])
 for m in ['llama-8b','qwen3-8b','glm4-9b']:
  meta=json.loads((here.parent/'inputs'/(m+'.json')).read_text())
  people=json.loads((here.parents[1]/meta['reference_file']).read_text())['people']
  previous=list(csv.DictReader(open(m+'_predictions.csv')))
  for attr,d in meta['attrs'].items():
   data=np.load('diagnostic_'+m+'_'+attr+'.npz')
   names=data['names'].tolist()
   assert int(data['layer'])==meta['layer'] and names[:3000]==[p['name'] for p in people]
   vals=d['values'];ix=[j for j,p in enumerate(people) if p['answers'].get(attr) in vals]
   y_train=np.array([vals.index(people[j]['answers'][attr]) for j in ix])
   it=[names.index(n) for n in d['test']]
   assert min(it)>=3000 and len(it)==300
   Y=np.array(d['labels'])
   assert [(r['name'],int(r['target_idx'])) for r in previous if r['attr']==attr]==list(zip(d['test'],Y))
   for mode in ['raw','centered']:
    for k in (5,20,50):
     x=(data['z']-(data['mean'] if mode=='centered' else 0))[:,:k].astype('float32')
     np.random.seed(0)
     svm=init_sgd_classifier()
     svm.fit(x[ix],y_train)
     pred=svm.predict(x[it])
     assert np.isfinite(svm.coef_).all()
     scores=(pred==Y).reshape(3,100).sum(1)
     writer.writerow([m,attr,meta['layer'],len(ix),len(vals),k,mode,*scores,round(float((pred==Y).mean())*100,4),int(data['nmatched']),float(data['err'])]);f.flush()
