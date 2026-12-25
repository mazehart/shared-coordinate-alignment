"""Paired direct replacement at reading-selected k, no reset."""
from pathlib import Path
from sca.coordinates import replace as replace_coordinates
import argparse,csv,json,os,torch
D=Path(__file__).resolve().parent
R=Path(os.environ['SCA_PROJECT_ROOT']).expanduser()/'runs' if os.environ.get('SCA_PROJECT_ROOT') else D.parents[1]
M={'llama-8b':8,'qwen3-8b':13,'glm4-9b':15}
A=['country','city','continent','occupation','domain','gender']
I='industry'
def load(p):return json.loads(p.read_text())
def read(p):return torch.load(p,map_location='cpu',weights_only=True)
def packet(m,k,six=False):
    meta=load(R/'lre_six_20261223'/'inputs'/(m+'.json'))
    li=load(R/meta['reference_file'])
    ind=R/'industry_7'/'basis'/m
    old=R/(f'name_single_20261223_s012/{m}_edit_relations' if k==20 else f'name_write_six_20261223/{m}_{k}')
    z=read(old/'seed0/shard0.pt')
    names=meta['attrs']['domain']['test'][:100]
    assert names==z['names'] and len(set(names))==100
    basis={a:(R/meta['reference_file']).parent/(a+'.pt') for a in A}
    cached=[(A,z)]
    if not six:
        li['attrs'][I]=load(ind/'list.json')['attrs'][I]
        basis[I]=ind/'industry.pt'
        cached.append(([I],read(ind/f'k{k}/seed0/shard0.pt')))
    for group,b in cached:
        assert b['ended'] and b['names']==names and b['layer']==M[m] and b['k']==k
        for a in group:
            assert b['values'][a]==li['attrs'][a]['values'] and basis[a].is_file()
            assert torch.isfinite(b['logp'][a]).all()
    return li,basis,names,cached

import numpy as np,sys,datetime
attrs=A+[I]
def ks(m):
    rows=list(csv.DictReader((D.parents[2]/'parameters/selected_widths.csv').open()))
    assert len(rows)==63
    t={a:[int(r['k_selected']) for r in rows if r['attribute']==a and r['model']==m] for a in attrs}
    assert all(len(v)==3 and len(set(v))==1 for v in t.values())
    return {a:(20,v[0]) for a,v in t.items()}
def rows_for(a,vals,m):
    return [('none',0,-1)]+[('replace',k,i) for k in ks(m)[a] for i in range(len(vals[a]))]
def layout(m):
    li,basis,names,cache=packet(m,20)
    vals={a:li['attrs'][a]['values'] for a in attrs}
    rows={a:rows_for(a,vals,m) for a in attrs}
    return li,basis,names,cache,vals,rows

def validate(m,z,n):
    li,basis,names,cache,vals,rows=layout(m)
    assert z['names']==names[:n] and z['k']==ks(m) and z['layer']==M[m] and z['rows']==rows and z['values']==vals and z['model']==m and z['seed']==0
    for a in attrs:
        lp=z['logp'][a]
        assert lp.shape==(n,len(rows[a]),len(vals[a])) and torch.isfinite(lp).all()
    assert z['ended']==(n==100)

def inputs(m):
    li,basis,names,cache,vals,rows=layout(m)
    root=R/'lre_six_20261223'
    full=load(root/'inputs'/(m+'.json'))['attrs']['domain']['test']
    groups=load(root/'read5/pairs'/(m+'.json'))
    groups[I]=load(root/'industry_ext/read5/pairs'/(m+'.json'))[I]
    requested={}
    for a in attrs:
        assert len(groups[a])==3
        for seed,group in enumerate(groups[a]):
            pool=set(full[seed*100:(seed+1)*100])
            for p in group:
                assert p['target'] and p['question']==a and p['base_answer']!=p['written_value']
                assert {p['base'],p['source']}<=pool
                requested.setdefault((p['base'],a),set()).add(vals[a].index(p['written_value']))
    scores={}
    path=D.parent/'selected_direct'/(m+'.pt')
    if path.exists():
        z=read(path);n=len(z['names']);validate(m,z,n)
        for j,name in enumerate(z['names']):
            for a in attrs:
                for idx in requested.get((name,a),()):
                    col=rows[a].index(('replace',ks_cache[m][a][-1],idx))
                    scores[name,a,idx]=z['logp'][a][j,col].tolist()
    print(m,'pairs',sum(len(g) for a in attrs for g in groups[a]),'unique',sum(map(len,requested.values())),'reused',len(scores))
    ck=D/(m+'.pt')
    if ck.exists():
        z=read(ck)
        assert z['model']==m and z['k']==ks_cache[m] and z['values']==vals
        scores.update(z['scores'])
    return vals,groups,requested,scores

def emit(m,vals,groups,scores,dest=D):
    hits=[]
    for a in attrs:
        for seed,group in enumerate(groups[a]):
            rows=[]
            for p in group:
                idx=vals[a].index(p['written_value'])
                key=(p['base'],a,idx)
                if key not in scores:break
                lp=scores[key]
                assert len(lp)==len(vals[a]) and np.isfinite(lp).all()
                rows.append(dict(p,pred_candidate=vals[a][lp.index(max(lp))],candidate_logp=lp))
            if len(rows)!=len(group):continue
            path=dest/m/a/(str(seed)+'.json')
            path.parent.mkdir(exist_ok=True,parents=True)
            tmp=path.with_suffix('.tmp')
            record=dict(model=m,attribute=a,seed=seed,layer=M[m],k=ks_cache[m][a][-1],operation='replace',ended=True,values=vals[a],rows=rows)
            if not path.exists():
                tmp.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False))
                tmp.replace(path)
            assert load(path)==record
            hits.append([m,a,seed,len(rows),sum(r['pred_candidate']==r['written_value'] for r in rows)])
    return hits

def run(m,requested,scores,groups):
    assert os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    torch.cuda.set_per_process_memory_fraction(.45)
    from sca import lm
    tok, model = lm.load(m, 'float32')
    dev=model.device
    d=M[m]
    names_all=[v['name'] for v in load(R.parent/'configs/pantheon_unique_names.json')]
    start = len(tok(lm.start(tok), add_special_tokens=False)['input_ids'])
    alone_ids = lambda n: tok(lm.start(tok) + ' ' + n, add_special_tokens=False)['input_ids']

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
    mu_last=X.mean(0).float()
    widths=ks(m)
    li,basis,names,cache,vals,rows=layout(m)
    V,C={},{}
    for a in attrs:
        kp=read(basis[a])
        h,_=last_and_early(vals[a])
        for K in widths[a]:
            u=kp['dirs'][d][:,:K].double().to(dev)
            V[a,K]=u
            pp=kp['place'][d][:,:K].double().to(dev)
            if pp.shape[1]<K:
                lookup={n:i for i,n in enumerate(names_all)}
                raw=X[[lookup[n] for n in kp['names']]]@u
                rel=(raw[:,:pp.shape[1]]-pp).norm()/pp.norm()
                print(a,K,'relative error',float(rel))
                assert rel<.01
                pp=raw.half().double()
            pp=pp-pp.mean(0)
            cv=(h-h.mean(0))@u
            C[a,K]=cv*(pp.pow(2).sum(1).mean().sqrt()/cv.pow(2).sum(1).mean().sqrt())
            assert torch.isfinite(C[a,K]).all()
    state={}
    def hook(module,inputs,output):
        pos=state.get('pos')
        if pos is None:return output
        h=(output[0] if isinstance(output,tuple) else output).clone()
        begin,stop=state['bounds']
        k=widths[a][-1]
        x=h[:,pos[-1]].double()
        u=V[a,k]
        w=C[a,k][targets[begin:stop]]
        h[:,pos[-1]]=(replace_coordinates(x,mu_last.double(),u,w)).to(h.dtype)
        return (h,)+tuple(output[1:]) if isinstance(output,tuple) else h
    handle=model.model.layers[d-1].register_forward_hook(hook)
    def option_logps(ids,opts,pos,begin,stop):
        batch=stop-begin
        state["bounds"]=(begin,stop)
        state['pos'] = pos
        out = model.model(torch.tensor([ids] * batch, device=dev), use_cache=True)
        state['pos'] = None
        cache = out.past_key_values
        first = model.lm_head(out.last_hidden_state[:, -1]).log_softmax(-1)
        res = torch.zeros(batch, len(opts), device=dev)
        for o, t in enumerate(opts):
            lp = first[:, t[0]].clone()
            if len(t) > 1:
                o2 = model.model(torch.tensor([t[:-1]] * batch, device=dev), past_key_values=cache, use_cache=True)
                lps = model.lm_head(o2.last_hidden_state).log_softmax(-1)
                lp = lp + lps[:, torch.arange(len(t) - 1, device=dev), torch.tensor(t[1:], device=dev)].sum(1)
                cache.crop(-(len(t) - 1))
            res[:, o] = lp
        return res.cpu()

    opts={a:[tok.encode(' '+v,add_special_tokens=False) for v in vals[a]] for a in attrs}
    prompt=lambda n,a:tok(lm.start(tok)+' '+n+f"\nQ: {li['attrs'][a]['wording']} {li['attrs'][a]['how']}\nA:",add_special_tokens=False)['input_ids']
    dest=D/(m+'.pt')
    work=[(n,a,sorted(j for j in ix if (n,a,j) not in scores)) for (n,a),ix in requested.items()]
    work=[r for r in work if r[-1]]
    with torch.no_grad():
        for num,(n,a,targets) in enumerate(work,1):
            base=alone_ids(n)
            ids=prompt(n,a)
            assert ids[:len(base)]==base
            batch=len(targets)
            size=max(1,int(os.getenv('TOKEN_BUDGET','6700'))//len(ids))
            p=torch.cat([option_logps(ids,opts[a],list(range(start,len(base))),lo,min(batch,lo+size)) for lo in range(0,batch,size)])
            assert torch.isfinite(p).all()
            for j,lp in zip(targets,p.tolist()):scores[n,a,j]=lp
            if num%20==0 or num==1 or num==len(work):
                tmp=dest.with_suffix('.tmp')
                torch.save(dict(model=m,k=widths,values=vals,scores=scores),tmp)
                tmp.replace(dest)
                print(datetime.datetime.now(),m,num,len(work),'unique predictions',len(scores))
            if num%100==0:emit(m,vals,groups,scores)
    handle.remove()

ks_cache={m:ks(m) for m in M}
if __name__=='__main__':
    if sys.argv[1]=='check':
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            for m in M:
                vals,groups,requested,scores=inputs(m)
                for (n,a),idx in requested.items():
                    for j in idx:scores.setdefault((n,a,j),[0.]*len(vals[a]))
                h=emit(m,vals,groups,scores,Path(tmp))
                assert len(h)==21
                print('schema test',m,sum(r[3] for r in h))
    else:
        m=sys.argv[1]
        vals,groups,requested,scores=inputs(m)
        if len(emit(m,vals,groups,scores))<21:
            run(m,requested,scores,groups)
        hits=emit(m,vals,groups,scores)
        assert len(hits)==21
        with (D/(m+'.csv')).open('w') as f:
            w=csv.writer(f);w.writerow(['model','attribute','seed','pairs','hits']);w.writerows(hits)
        print('verified',m)
