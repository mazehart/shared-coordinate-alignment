from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import json, csv, statistics
from pathlib import Path
from collections import Counter,defaultdict
out = artifact('lre_six_20261223/full_read_v1')
root = out.parent
summary = []
def clean(x):
    return x.split('\n')[0].strip().rstrip('.').split('. ')[0].split('  ')[0].strip()
for m in ['llama-8b','qwen3-8b','glm4-9b']:
    meta=json.loads((root/'inputs'/f'{m}.json').read_text())
    f,=root.parent.glob(f'all_answers_{m}_*/all.json')
    raw=json.loads(f.read_text())['answers']
    rows=list(csv.DictReader((root/'probe'/f'{m}_predictions.csv').open()))
    result={}
    key=str.lower if m.startswith('glm') else str
    for a,z in meta['attrs'].items():
        names=z['test']
        pr=[r for r in rows if r['attr']==a]
        assert len(names)==300 and names==[r['name'] for r in pr]
        values=list(z['values'])
        canon={key(v):v for v in values}
        assert len(canon)==len(values)
        choices=defaultdict(Counter)
        for d in raw.values():
            for v in map(clean,d[a]):
                if v: choices[key(v)][v]+=1
        extra=sorted({key(v) for n in names for v in map(clean,raw[n][a]) if v}-set(canon))
        for k in extra:
            v=choices[k].most_common(1)[0][0]
            canon[k]=v
            values.append(v)
        labels=[canon.get(key(clean(raw[n][a][0]))) for n in names]
        probe=[r['pred'] for r in pr]
        assert all(v==values[int(r['pred_idx'])] for v,r in zip(probe,pr))
        result[a]=dict(values=values,names=names,labels=labels,probe=probe,fit_count=len(z['values']))
        for s in range(3):
            idx=[i for i in range(100*s,100*(s+1)) if labels[i]]
            classes={labels[i] for i in idx}
            ba=100*statistics.mean(statistics.mean(probe[i]==v for i in idx if labels[i]==v) for v in classes)
            summary.append([m,a,s,len(idx),len(classes),len(z['values']),len(values),sum(labels[i] not in z['values'] for i in idx),ba])
        print(m,a,len(values),labels.count(None),round(statistics.mean(r[-1] for r in summary[-3:]),2),flush=True)
    (out/f'{m}.json').write_text(json.dumps(result,ensure_ascii=False))
with (out/'probe_ba.csv').open('w') as h:
    w=csv.writer(h)
    w.writerow(['model','attribute','seed','valid_n','represented','fit_count','vocab','outside_fit_n','probe_ba'])
    w.writerows(summary)
print('avg',statistics.mean(r[-1] for r in summary))
