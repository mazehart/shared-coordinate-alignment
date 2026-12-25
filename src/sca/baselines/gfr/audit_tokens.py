from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from sca.baselines.gfr.data import prepare,LAYERS,SUBJECTS
from transformers import AutoTokenizer
import sys
sys.path.insert(0, str(artifact('gfr_matched/read')))
from probe.data import first_content_token_id
for m in LAYERS:
    tok=AutoTokenizer.from_pretrained(SUBJECTS[m],local_files_only=True)
    for d in prepare(m):
        bad={v for v,i in d['token'].items() if first_content_token_id(tok,"\nA:",v)!=i}
        print("COMPARE",m,d['attribute'],len(bad),sum(t in bad for t in d['train_y']),sum(t in bad for t in d['test_y']),flush=True)
