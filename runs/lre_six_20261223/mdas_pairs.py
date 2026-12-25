from mdas import *
from transformers import AutoTokenizer
for m in ['llama-8b','qwen3-8b','glm4-9b']:
    meta=json.loads(Path('inputs',m+'.json').read_text())
    tok=AutoTokenizer.from_pretrained(lm.path_of(m),local_files_only=True)
    attrs=meta['attrs'];d=attrs['country']
    refs={p['name']:p['answers'] for p in json.loads((ROOT.parent/meta['reference_file']).read_text())['people']}
    refs=compatible(meta,tok,refs)
    vl={n:refs[n] for n in d['val']}
    # This dry run exercises train/test samplers; validation labels are not used or saved.
    cases={s:(src,raw) for s,src,raw in pair_sets(meta,tok,refs,vl)}
    src,_=cases['val']
    for s in '012':
        src,raw=cases[s]
        counter=collections.Counter()
        for k,rows in raw.items():
            for row in rows:
                t=src.attr_prompt_to_split[row['split']][0]
                counter[t]+=1
                assert row['entity']!=row['source_entity']
        print('TEST',m,s,counter)
    seed(0)
    train_raw=gen_train_split(src,str,valid,first_n=20000)
    print('TRAIN',m,{k:len(v) for k,v in train_raw.items()})
    print('LOC',m,locations(tok,source(meta,tok,refs,d['test'],{n:refs[d['val'][0]] for n in d['test']})))
