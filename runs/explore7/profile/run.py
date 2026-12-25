"""Seven-attribute profile construction and matched reverse ranking, seed 0."""
import collections, json, os, random, sys
from pathlib import Path
import torch
from sca import lm

ROOT = Path(__file__).resolve().parent
RUN = ROOT.parents[1]
MODELS = {'llama-8b':8,'qwen3-8b':13,'glm4-9b':15}
ATTR = ['gender','country','continent','occupation','domain','city','industry']
S = ['intact','reset','inserted']
N = 100
K = 20
QNAME = "\nQ: What is this person's full name? Answer with the name only.\nA:"

def read(p):
    return json.loads(p.read_text())

def save(p, data):
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    tmp.replace(p)

def sources(m):
    meta = read(RUN/'lre_six_20261223'/'inputs'/f'{m}.json')
    assert meta['layer']==MODELS[m]
    ref = RUN/meta['reference_file']
    refs = [x['name'] for x in read(ref)['people']]
    carriers = meta['attrs']['country']['test'][:N]
    assert len(set(refs))==3000 and len(set(carriers))==N and not set(refs).intersection(carriers)
    ind = RUN/'industry_7'/'basis'/m
    assert read(ind/'plan.json')['seeds'][0]==carriers
    spec = read(ind/'list.json')['attrs']['industry']
    info = dict(meta['attrs'])
    info['industry'] = dict(values=spec['values'],suffix=f"\nQ: {spec['wording']} {spec['how']}\nA:")
    assert all(info[a]['test'][:N]==carriers for a in ATTR if a!='industry')
    paths = {a:(ind if a=='industry' else ref.parent)/f'{a}.pt' for a in ATTR}
    assert all(p.is_file() for p in paths.values())
    return refs, carriers, info, paths

def ranks(logp):
    # Stable candidate-index order resolves any exactly equal scores.
    assert logp.shape==(N,3,N) and torch.isfinite(logp).all()
    return logp.argsort(dim=-1,descending=True,stable=True).argsort(dim=-1).diagonal(dim1=0,dim2=2).T+1

def summarize(r):
    return {s:{**{f'Recall@{k}':float((r[:,j]<=k).double().mean()) for k in (1,5,10)},
               'MRR':float(r[:,j].double().reciprocal().mean())} for j,s in enumerate(S)}

def batches(texts):
    groups = collections.defaultdict(list)
    for i,ids in enumerate(texts):
        groups[len(ids)].append(i)
    for group in groups.values():
        for i in range(0, len(group), 16):
            yield group[i:i+16]

@torch.no_grad()
def score(model, ids, opts):
    # Same complete-continuation likelihood as edit_person.py, batching equally long prompts.
    dev = ids.device
    output = model.model(ids,use_cache=True)
    cache = output.past_key_values
    first = model.lm_head(output.last_hidden_state[:,-1]).log_softmax(-1)
    result = first[:,[t[0] for t in opts]].clone()
    for j,t in enumerate(opts):
        if len(t)==1: continue
        sub = model.model(torch.tensor([t[:-1]]*len(ids),device=dev),past_key_values=cache,use_cache=True)
        lp = model.lm_head(sub.last_hidden_state).log_softmax(-1)
        result[:,j] += lp[:,torch.arange(len(t)-1,device=dev),torch.tensor(t[1:],device=dev)].sum(1)
        cache.crop(-(len(t)-1))
    assert torch.isfinite(result).all()
    return result.cpu()

def hook_for(Q, mu_early, mu_last, start, end, add):
    active=True
    def hook(module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        nonlocal active
        if not active: return output
        active=False
        h = h.clone()
        # Packed triplets in S order. Only reset and insertion are modified.
        batch = torch.arange(h.shape[0],device=h.device)
        edited = batch[batch%3!=0]
        for ps,mu in ((slice(start,end-1),mu_early),(slice(end-1,end),mu_last)):
            x = h[edited,ps].float()
            h[edited,ps] = (x-((x-mu)@Q)@Q.T).to(h.dtype)
        h[2::3,end-1] += add.to(h.dtype)
        return (h,)+output[1:] if isinstance(output,tuple) else h
    return hook

@torch.no_grad()
def run(m, model, tok):
    refs, carriers, info, paths = sources(m)
    dev=model.device
    d=MODELS[m]
    names_all=[q['name'] for q in read(RUN.parent/'configs/pantheon_unique_names.json')]
    enc=lambda text:tok.encode(text, add_special_tokens=False)
    start = len(enc(lm.start(tok)))
    alone_ids = lambda n: enc(lm.start(tok)+' '+n)
    @torch.no_grad()
    def last_and_early(texts):
        lasts, esum, en = [], torch.zeros(model.config.hidden_size, dtype=torch.float64, device=dev), 0
        for i in range(0, len(texts), 64):
            ids = [alone_ids(n) for n in texts[i: i + 64]]
            width = max(len(x) for x in ids)
            h = model.model(torch.tensor([x + [0] * (width - len(x)) for x in ids], device=dev), output_hidden_states=True).hidden_states[d]
            lasts.append(h[torch.arange(len(ids), device=dev), torch.tensor([len(x) - 1 for x in ids], device=dev)].double())
            rr = torch.tensor([r for r, x in enumerate(ids) for _ in range(start, len(x) - 1)], device=dev, dtype=torch.long)
            cc = torch.tensor([c for x in ids for c in range(start, len(x) - 1)], device=dev, dtype=torch.long)
            if len(rr):
                esum += h[rr, cc].double().sum(0)
                en += len(rr)
        return torch.cat(lasts), esum / max(en, 1)
    X, early = last_and_early(names_all)
    ev, vec = torch.linalg.eigh(torch.cov(X.T))
    pin = ev.clamp(min=0) < 1e-3 * ev.max()
    Q = vec[:, ~pin].float()
    mu_last, mu_early = X.mean(0).float(), early.float()
    prompts={**{a:info[a]['suffix'] for a in ATTR},'name':QNAME}
    def ids(n,a):
        return enc(lm.start(tok)+' '+n+prompts[a])
    def prefix(n):
        base=alone_ids(n)
        return all(ids(n,a)[:len(base)]==base for a in prompts)
    assert all(map(prefix,carriers)), 'carrier tokenization mismatch'
    # Retain the old full-name candidate convention including generated leading spaces.
    stops={i for i in range(len(tok)) if '\n' in tok.decode([i])}|{tok.eos_token_id}
    targets=[]; candidates=[]; excluded=[]
    for name in random.Random(0).sample(refs,len(refs)):
        if not prefix(name):
            excluded.append([name,'prefix']);continue
        inp=torch.tensor([ids(name,'name')], device=dev)
        gen=model.generate(inp,attention_mask=torch.ones_like(inp),max_new_tokens=24,do_sample=False,
                           pad_token_id=tok.eos_token_id)[0,inp.shape[1]:].tolist()
        ans=[]
        for t in gen:
            if t in stops:break
            ans.append(t)
        full=tok.decode(ans)
        if not full.strip() or full.strip() in {x.strip() for x in candidates}:
            excluded.append([name,'empty or duplicate answer']);continue
        targets.append(name);candidates.append(full)
        if len(targets)==N:break
    assert len(set(targets))==len(candidates)==N
    name_opts=[enc(' '+n) for n in targets]
    generated_opts=[enc(n) for n in candidates]
    assert len(set(map(tuple,name_opts)))==len(set(map(tuple,generated_opts)))==N
    merged=list(dict.fromkeys(map(tuple,name_opts+generated_opts)))
    indices={tokens:i for i,tokens in enumerate(merged)}
    scores={}; values={}; direction_sum=torch.zeros((N,model.config.hidden_size),device=dev)
    profiles=[{} for _ in targets]
    for a in ATTR:
        vals=values[a]=info[a]['values']
        options=[enc(' '+v) for v in vals]
        inputs=[ids(n,a) for n in targets]
        lp=torch.full((N,len(vals)),float('nan'))
        for ix in batches(inputs):
            lp[ix]=score(model,torch.tensor([inputs[i] for i in ix],device=dev),options)
        assert torch.isfinite(lp).all()
        scores[a]=lp
        winner=lp.argmax(-1).tolist()
        for i,j in enumerate(winner): profiles[i][a]=vals[j]
        kp=torch.load(paths[a],map_location='cpu',weights_only=False)
        V=kp['dirs'][d][:,:K].double().to(dev)
        place=kp['place'][d][:,:K].double().to(dev)
        assert V.shape[1]==K and place.shape[1]==K
        place=place-place.mean(0)
        h,_=last_and_early(vals)
        cv=(h-h.mean(0))@V
        scale=place.pow(2).sum(1).mean().sqrt()/cv.pow(2).sum(1).mean().sqrt()
        direction_sum+=(scale*cv@V.T).float()[winner]
        del kp
        print(m,a,'target profiles',len(set(winner)),flush=True)
    assert torch.isfinite(direction_sum).all()
    def edited(a,options):
        inputs=[ids(n,a) for n in carriers]
        lp=torch.full((N,3,len(options)),float('nan'))
        for ix in batches(inputs):
            end=len(alone_ids(carriers[ix[0]]))
            assert all(len(alone_ids(carriers[i]))==end for i in ix)
            x=torch.tensor([inputs[i] for i in ix],device=dev).repeat_interleave(3,dim=0)
            edit=hook_for(Q,mu_early,mu_last,start,end,direction_sum[ix])
            handle=model.model.layers[d-1].register_forward_hook(edit)
            try:
                lp[ix]=score(model,x,options).reshape(len(ix),3,-1)
            finally:handle.remove()
        assert torch.isfinite(lp).all()
        return lp
    edited_scores={a:edited(a,[enc(' '+v) for v in values[a]]) for a in ATTR}
    joint=edited('name',merged)
    name_scores=joint[:,:,[indices[tuple(t)] for t in name_opts]]
    generated_scores=joint[:,:,[indices[tuple(t)] for t in generated_opts]]
    rank=ranks(name_scores)
    generated_rank=ranks(generated_scores)
    prof=[tuple(p[a] for a in ATTR) for p in profiles]
    counts=collections.Counter(prof)
    attr_hits=torch.stack([edited_scores[a].argmax(-1)==scores[a].argmax(-1)[:,None] for a in ATTR],-1)
    rows=[]
    for i in range(N):
        rows.append(dict(index=i,target=targets[i],carrier=carriers[i],candidate=" "+targets[i],generated_candidate=candidates[i],
            profile=profiles[i],profile_multiplicity=counts[prof[i]],ranks=dict(zip(S,rank[i].tolist())),generated_ranks=dict(zip(S,generated_rank[i].tolist())),
            answers={s:{a:values[a][int(edited_scores[a][i,j].argmax())] for a in ATTR} for j,s in enumerate(S)}))
    dest=ROOT/m
    dest.mkdir(exist_ok=True)
    tmp=dest/'logp.tmp'
    torch.save(dict(name=name_scores,generated=generated_scores,target=scores,edited=edited_scores),tmp)
    tmp.replace(dest/'logp.pt')
    result=dict(model=m,layer=d,seed=0,k=K,prompts=prompts,values=values,states=S,attrs=ATTR,
                n=N,excluded=excluded,unique_profiles=len(counts),
                repeated_profiles=sum(x>1 for x in counts.values()),targets_with_repeats=sum(x for x in counts.values() if x>1),
                metrics=summarize(rank),generated_metrics=summarize(generated_rank),all_seven_hits=dict(zip(S,attr_hits.all(-1).sum(0).tolist())),rows=rows)
    save(dest/'result.json',result)

def verify(m):
    p=ROOT/m
    refs,carriers,_,_=sources(m)
    result=read(p/'result.json')
    z=torch.load(p/'logp.pt',map_location='cpu',weights_only=True)
    rank=ranks(z['name'])
    assert result['metrics']==summarize(rank)
    generated_rank=ranks(z['generated'])
    assert result['generated_metrics']==summarize(generated_rank)
    assert result['attrs']==ATTR and result['layer']==MODELS[m] and result['k']==K and result['seed']==0
    rows=result['rows']
    assert len(rows)==len({x['target'] for x in rows})==len({x['candidate'].strip() for x in rows})==N
    assert [x['carrier'] for x in rows]==carriers and set(x['target'] for x in rows)<=set(refs)
    for i,x in enumerate(rows):
        assert x['candidate']==' '+x['target'] and x['ranks']==dict(zip(S,rank[i].tolist()))
        assert x['generated_ranks']==dict(zip(S,generated_rank[i].tolist()))
        for a in ATTR:
            vals=result['values'][a]
            assert x['profile'][a]==vals[int(z['target'][a][i].argmax())]
            for j,s in enumerate(S):
                assert x['answers'][s][a]==vals[int(z['edited'][a][i,j].argmax())]
    for s in S:
        assert result['all_seven_hits'][s]==sum(x['profile']==x['answers'][s] for x in rows)
    return {k:v for k,v in result.items() if k not in ['rows','values','prompts','excluded']}

if __name__=='__main__':
    m=sys.argv[1]
    if m=='verify':
        save(ROOT/'summary.json',{key:verify(key) for key in MODELS})
    else:
        assert m in MODELS
        if not (ROOT/m/'result.json').exists():
            sources(m)
            assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and ',' not in os.environ['CUDA_VISIBLE_DEVICES']
            torch.cuda.set_per_process_memory_fraction(.45)
            tok,model=lm.load(m,'float32')
            run(m,model,tok)
        print(verify(m))
