"""Adapter for original RAVEL MDAS for Industry with six unchanged attributes."""
# Upstream: explanare/ravel@e421fc9 (MIT) with stanfordnlp/pyvene@d29f959 (Apache 2.0), vendored in third_party/.
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import sys,os,json,random,hashlib,types,collections
from pathlib import Path
EXT=artifact('lre_six_20261223/industry_ext')
ROOT=EXT.parent
os.chdir(ROOT)
from common.paths import THIRD_PARTY
sys.path[:0]=[str(THIRD_PARTY/s) for s in ('ravel/scripts','ravel/src','pyvene')]
import torch,numpy as np,pyvene as pv,datasets
from transformers import LlamaForCausalLM
from utils.generate_ravel_instance import RAVELMetadata,gen_train_split,gen_entity_test_split
from utils.metric_utils import compute_metrics,compute_disentangle_score
from baselines.ravel.industry_training import train_intervention,LowRankRotatedSpaceIntervention
from common.scoring import prompt_ids,get_states,score
from common import lm
datasets.disable_progress_bars()

class ExplicitTokens:
    """Prompt contains explicit BOS; labels start with ' '. Offset 0 for all models."""
    name_or_path='explicit'
    def __init__(self,tok):
        self.tok=tok
        self.padding_side='left'
        self.pad_token_id=tok.pad_token_id
    def __call__(self,*args,**kwargs):
        self.tok.padding_side=self.padding_side
        return self.tok(*args,**kwargs,add_special_tokens=False)
    def batch_decode(self,*args,**kwargs):
        return self.tok.batch_decode(*args,**kwargs)

def configure(model):
    # Same module path and hidden dimension on the three checkpoints.
    for mapping in (pv.type_to_module_mapping,pv.type_to_dimension_mapping):
        mapping[type(model)]=mapping[LlamaForCausalLM]
    model.eval().requires_grad_(False)
    model.config.use_cache=False
    old=model.prepare_inputs_for_generation
    def prepare(input_ids,attention_mask,**kwargs):
        d=old(input_ids=input_ids,attention_mask=attention_mask,**kwargs)
        if d.get('position_ids') is None:
            d['position_ids']=(attention_mask.long().cumsum(-1)-1).masked_fill(attention_mask==0,1)
        return d
    model.prepare_inputs_for_generation=prepare

def seed(v):
    torch.manual_seed(v);np.random.seed(v);random.seed(v)

def source(meta,tok,train_labels,eval_names,eval_labels):
    attrs=meta['attrs']
    templates={a:(tok.bos_token or '\n')+' %s'+q['suffix'] for a,q in attrs.items()}
    entity_to_split={n:'train' for n in train_labels}
    entity_to_split.update({n:'test' for n in eval_names})
    entity_to_split.update({n:'val' for n in attrs['country']['val']})
    answers={**train_labels,**eval_labels}
    outputs={p%n:(' '+row[a] if row[a] in attrs[a]['values'] else '') for n,row in answers.items() for a,p in templates.items()}
    return RAVELMetadata(meta['model'],entity_to_split,{a:{p:'train'} for a,p in templates.items()},
        {p:(a,'train') for a,p in templates.items()},{},outputs)

def valid(x,y):
    return bool(x and y and x!=y)

def compatible(meta,tok,refs):
    d=meta['attrs']['country']
    def valid_name(n):
        try: prompt_ids(tok,n,d['suffix'])
        except ValueError: return False
        return True
    dropped=[n for n in refs if not valid_name(n)]
    print('Names with merged final token in reference set',len(dropped),dropped,flush=True)
    references={n:row for n,row in refs.items() if n not in dropped}
    assert all(valid_name(n) for n in d['test'])
    val=[n for n in d['val'] if n in references]
    if len(val)<64:
        val+=random.Random(0).sample([n for n in references if n not in val],64-len(val))
        for q in meta['attrs'].values():q['val']=val
    return references

def locations(tok,metadata):
    loc={};mx=0
    for p in metadata.attr_prompt_to_split:
        suffix=p.split('%s')[1]
        offsets=set()
        for name in metadata.entity_to_split:
            ids,pos=prompt_ids(tok,name,suffix)
            offsets.add(pos-len(ids));mx=max(mx,len(ids))
        assert len(offsets)==1, (p,offsets)
        loc[p]=offsets.pop()
    return {p:dict(max_input_length=mx,inv_position=[mx+k]) for p,k in loc.items()}

def train(model,tok,metadata,a,layer,k,raw,loc,out,epochs,bs,cause,iso):
    cfg=dict(training_tasks={t:'match_source' if t==a else 'match_base' for t in metadata.attr_to_prompt},
        task_to_prompts=metadata.attr_to_prompt, training_epoch=epochs,init_lr=1e-4,
        regularization_coefficient=0,intervention_dimension=k,max_output_tokens=1,
        intervenable_config=dict(intervenable_layer=layer-1,intervenable_representation_type='block_output',
            intervenable_unit='pos',max_number_of_units=1,intervenable_interventions_type=LowRankRotatedSpaceIntervention),
        split_to_inv_locations=loc,max_train_percentage=1.,training_batch_size=bs,
        cause_task_sample_size=cause,iso_task_sample_size=iso,log_dir=str(out))
    assert all(t+'-train' in raw and raw[t+'-train'] for t in metadata.attr_to_prompt)
    ds={key:datasets.Dataset.from_list(rows) for key,rows in raw.items()}
    inv,_=train_intervention(cfg,model,ExplicitTokens(tok),ds)
    return inv

def tiny(m):
    import transformers as t
    tok=t.AutoTokenizer.from_pretrained(lm.path_of(m),local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    config=t.AutoConfig.from_pretrained(lm.path_of(m),local_files_only=True)
    config.hidden_size=32;config.intermediate_size=64;config.num_hidden_layers=2
    config.num_attention_heads=4;config.num_key_value_heads=2;config.head_dim=8
    config.torch_dtype=torch.float32
    if hasattr(config,'layer_types'):config.layer_types=config.layer_types[:2]
    model=t.AutoModelForCausalLM.from_config(config).float().eval()
    return tok,model

def pair_sets(meta,tok,refs,vl):
    d=meta['attrs']['country']
    train_labels={**refs,**vl}
    for seed_id in range(3):
        seed(100+seed_id)
        names=d['test'][100*seed_id:100*(seed_id+1)]
        labels={n:{a:q['values'][q['labels'][100*seed_id+j]] for a,q in meta['attrs'].items()} for j,n in enumerate(names)}
        assert len(labels)==100 and not set(names)&set(train_labels)
        src=source(meta,tok,train_labels,names,labels)
        rows=gen_entity_test_split(src,str,valid,first_n=256)
        if seed_id==0:
            yield 'val',src,{k:v for k,v in rows.items() if k.endswith('-val')}
        yield str(seed_id),src,{k:v for k,v in rows.items() if k.endswith('-test')}

def save(data,f):
    t=f.with_suffix('.tmp')
    if f.suffix=='.pt':torch.save(data,t)
    else:t.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False))
    t.replace(f)

def first_ids(tok,strings):
    return torch.tensor([tok.encode(x,add_special_tokens=False)[0] for x in strings])[:,None]

@torch.no_grad()
def evaluate(a,meta,tok,model,rotate,src,raw,states,full=False):
    from common.scoring import _batches,_forward
    from torch.nn.utils.parametrize import cached
    results={};scores={};iso=collections.defaultdict(list);cause=collections.defaultdict(list)
    layer=meta['layer']
    with cached():
        for key,rows in raw.items():
            if not rows:continue
            t=src.attr_prompt_to_split[rows[0]['split']][0]
            suffix=meta['attrs'][t]['suffix']
            names=[r['entity'] for r in rows]
            donors=[r['source_entity'] for r in rows]
            assert all(r['label']!=r['inv_label'] for r in rows)
            # Run the actual MDAS module once per pair. The name state does
            # not depend on the words that follow it in a causal transformer.
            h=torch.stack([states[n] for n in names])
            g=torch.stack([states[n] for n in donors])
            change=rotate(h,g)-h
            pred=torch.empty((len(names),1),dtype=torch.long,device=model.device)
            for ix,x,positions in _batches(model,tok,names,suffix,layer,16,None):
                _,o,_=_forward(model,x,positions,layer,change[ix])
                pred[ix,0]=model.lm_head(o).argmax(-1)
            pred=pred.cpu()
            log={}
            for label,field in [('label','base_labels'),('inv_label','labels')]:
                expected=first_ids(tok,[r[label] for r in rows])
                log[field]=compute_metrics([pred],[expected],pad_token_id=tok.pad_token_id,last_n_tokens=1)
            scores[key]={'metrics':log}
            (cause if t==a else iso)[t].append(key)
            if full:
                values=meta['attrs'][t]['values']
                lp=score(model,tok,names,suffix,layer,values,delta=change,batch=16).cpu()
                assert torch.isfinite(lp).all()
                results[key]=[dict(base=n,source=s,source_question=src.attr_prompt_to_split[r['source_split']][0],
                    question=t,target=t==a,base_answer=r['label'].strip(),source_answer=r['inv_label'].strip(),
                    written_value=src.prompt_to_output[next(iter(src.attr_to_prompt[a]))%s].strip(),
                    pred_token=int(pred[j,0]),pred_candidate=values[int(lp[j].argmax())],candidate_logp=lp[j].tolist())
                    for j,(n,s,r) in enumerate(zip(names,donors,rows))]
    assert len(iso)==6 and len(cause)==1
    return dict(metrics=compute_disentangle_score(scores,iso,cause),tasks=scores,rows=results)

def go():
    from baselines.ravel.task_lock import claim
    m,a=sys.argv[1:3]
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES')
    with claim((EXT/'mdas512')/m/a,bool(os.environ.get('SCA_LEGACY_QUEUE_GPU') and gpu == os.environ['SCA_LEGACY_QUEUE_GPU'])) as acquired:
        if not acquired:
            print('skip active or complete',m,a,gpu,flush=True)
            return
        print('claim',m,a,gpu,flush=True)
        run_task()

def run_task():
    m,a=sys.argv[1:3]
    assert a=='industry'
    meta=json.loads((EXT/'inputs'/f'{m}.json').read_text())
    frozen=json.loads((EXT/'read5'/'pairs'/f'{m}.json').read_text())[a]
    assert len(meta['attrs'])==7 and len(frozen)==3
    assert meta['layer']=={'llama-8b':8,'qwen3-8b':13,'glm4-9b':15}[m]
    attrs=meta['attrs'];d=attrs[a]
    out=(EXT/'mdas512')/m/a;out.mkdir(exist_ok=True,parents=True)
    if (out/'completed.json').exists():return
    torch.cuda.set_per_process_memory_fraction(float(os.getenv('CAP','.60')))
    tok,model=lm.load(m,'float32');configure(model)
    refs={p['name']:p['answers'] for p in json.loads((ROOT.parent/meta['reference_file']).read_text())['people']}
    assert len(refs)==3000 and not set(refs)&set(d['test'])
    assert all(q['test']==d['test'] and q['val']==d['val'] for q in attrs.values())
    refs=compatible(meta,tok,refs)
    valfile=out.parent/'val.json'
    import fcntl
    with (out.parent/'val.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if valfile.exists():vl=json.loads(valfile.read_text())
        else:
            vl={n:{} for n in d['val']}
            for t,q in attrs.items():
                y=score(model,tok,d['val'],q['suffix'],meta['layer'],q['values'],batch=16).argmax(1)
                for n,i in zip(d['val'],y.tolist()):vl[n][t]=q['values'][i]
            save(vl,valfile)
    cases={s:(src,raw) for s,src,raw in pair_sets(meta,tok,refs,vl)}
    for s,group in enumerate(frozen):
        src,raw=cases[str(s)]
        actual=[(k,r['entity'],r['source_entity'],r['label'].strip(),r['inv_label'].strip(),src.attr_prompt_to_split[r['source_split']][0])
                for k,rows in raw.items() for r in rows if src.attr_prompt_to_split[r['split']][0]==a]
        assert actual==[(r['split'],r['base'],r['source'],r['base_answer'],r['written_value'],r['source_question']) for r in group] and actual
    src,rval=cases['val']
    loc=locations(tok,source(meta,tok,{**refs,**vl},d['test'],{n:refs[d['val'][0]] for n in d['test']}))
    # Build training examples only from reference names (validation excluded).
    seed(0)
    train_raw=gen_train_split(src,str,valid,first_n=20000)
    for rows in train_raw.values():
        random.shuffle(rows)
        assert all(r['entity'] not in vl and r['source_entity'] not in vl for r in rows)
    print('MDAS training pairs', {t:len(rows) for t,rows in train_raw.items()},flush=True)
    names=list(dict.fromkeys(d['val']+d['test']))
    x,_=get_states(model,tok,names,d['suffix'],meta['layer'],16)
    states=dict(zip(names,x))
    k=512
    path=out/'k512.pt'
    if not path.exists():
        seed(0)
        print('training',m,a,k,flush=True)
        inv=train(model,tok,src,a,meta['layer'],k,train_raw,loc,out/'tb512',3,16,20000,5000)
        rotate=next(iter(inv.interventions.values()))[0]
        save(rotate.state_dict(),path)
        del inv,rotate
        torch.cuda.empty_cache()
    print('loading fixed rank',m,a,k,path,flush=True)
    rotate=LowRankRotatedSpaceIntervention(embed_dim=model.config.hidden_size,low_rank_dimension=k)
    rotate.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    rotate=rotate.to(model.device).eval()
    for s in ('0','1','2'):
        if (out/f'seed{s}.json').exists(): continue
        src,rt=cases[s]
        print('test start',m,a,k,s,flush=True)
        result=evaluate(a,meta,tok,model,rotate,src,rt,states,True)
        actual=[dict(r,split=k) for k,rows in result['rows'].items() for r in rows if r['target']]
        assert len(actual)==len(frozen[int(s)]) and all(all(row[k]==v for k,v in pair.items()) for pair,row in zip(frozen[int(s)],actual))
        save(result,out/f'seed{s}.json')
        print(m,a,s,k,result['metrics'],flush=True)
    save(dict(layer=meta['layer'],model=m,attr=a,fixed_rank=k,epochs=3,
              values={t:q['values'] for t,q in attrs.items()}),out/'completed.json')

if __name__=='__main__':go()
