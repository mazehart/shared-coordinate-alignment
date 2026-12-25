"""Freeze RAVEL target pairs for LRE. Run in the RAVEL environment; --root is the trial directory.
Only the output directory is written. No model weights or future MDAS runs required.
"""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import os,sys,json,argparse
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2')
p=argparse.ArgumentParser()
p.add_argument('--root',type=Path,default=artifact('lre_six_20261223'))
p.add_argument('--out',type=Path,default=artifact('lre_six_20261223/read5')/'pairs')
args=p.parse_args()
root=args.root.resolve()
out=args.out.resolve()
from baselines.ravel import mdas as md
from transformers import AutoTokenizer
assert not md.torch.cuda.is_available()
out.mkdir(parents=True,exist_ok=True)
def read(f):return json.loads(f.read_text())

def collect(meta,tok,refs,vl):
    result={a:[[],[],[]] for a in meta['attrs']}
    for s,src,raw in md.pair_sets(meta,tok,refs,vl):
        if s=='val':continue
        for key,rows in raw.items():
            for r in rows:
                a=src.attr_prompt_to_split[r['split']][0]
                b=src.attr_prompt_to_split[r['source_split']][0]
                v=src.prompt_to_output[next(iter(src.attr_to_prompt[a]))%r['source_entity']].strip()
                assert v==r['inv_label'].strip() and v!=r['label'].strip()
                result[a][int(s)].append(dict(base=r['entity'],source=r['source_entity'],
                    written_value=v,base_answer=r['label'].strip(),source_answer=r['inv_label'].strip(),
                    source_question=b,question=a,split=key,target=True))
    return result

for model in ['llama-8b','qwen3-8b','glm4-9b']:
    meta=read(root/'inputs'/f'{model}.json')
    tok=AutoTokenizer.from_pretrained(md.lm.path_of(model),local_files_only=True)
    refs={r['name']:r['answers'] for r in read(root.parent/meta['reference_file'])['people']}
    assert len(refs)==3000
    refs=md.compatible(meta,tok,refs)
    # Validation sampling uses independent people. Every validation answer
    # is a nonempty candidate. Its value affects validation weights, but
    # random.choices consumes exactly k draws regardless of those weights.
    vl={n:{a:q['values'][0] for a,q in meta['attrs'].items()} for n in meta['attrs']['country']['val']}
    assert len(vl)==64
    pairs=collect(meta,tok,refs,vl)
    alt={n:{a:q['values'][j%len(q['values'])] for a,q in meta['attrs'].items()} for j,n in enumerate(vl)}
    assert collect(meta,tok,refs,alt)==pairs
    old=root/'mdas512'/model
    if (old/'val.json').exists():
        real=read(old/'val.json')
        assert set(real)==set(vl) and collect(meta,tok,refs,real)==pairs
    for f in sorted(old.glob('*/seed*.json')):
        actual=[]
        for key,rows in read(f)['rows'].items():
            for row in rows:
                if row['target']:actual.append(dict(row,split=key))
        ready=pairs[f.parent.name][int(f.stem[4:])]
        assert len(actual)==len(ready)>0
        for i,(x,y) in enumerate(zip(ready,actual)):
            assert all(y[k]==v for k,v in x.items()),(f,i,x,y)
        print('VERIFIED',f,len(ready))
    assert all(len(s)==3 and all(s) for s in pairs.values()) and len(pairs)==6
    dest=out/f'{model}.json'
    tmp=dest.with_suffix('.tmp')
    tmp.write_text(json.dumps(pairs,ensure_ascii=False))
    tmp.replace(dest)
    print('FROZEN',model,{a:list(map(len,s)) for a,s in pairs.items()})
