"""Off-target retention under direct replacement with reading-selected k."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
from pathlib import Path
from method.coordinates import replace as replace_coordinates
import argparse,csv,json,os,torch
D=artifact('explore7/optimal_interference')
SEED=int(os.environ.get('SCA_SEED','0'))
assert SEED in (0,1,2)
if SEED: D=artifact(f'explore7/interference_rep{SEED}')
R=RUNS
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
    z=read(old/f'seed{SEED}/shard0.pt')
    names=meta['attrs']['domain']['test'][100*SEED:100*(SEED+1)]
    assert names==z['names'] and len(set(names))==100
    basis={a:(R/meta['reference_file']).parent/(a+'.pt') for a in A}
    cached=[(A,z)]
    if not six:
        li['attrs'][I]=load(ind/'list.json')['attrs'][I]
        basis[I]=ind/'industry.pt'
        cached.append(([I],read(ind/f'k{k}/seed{SEED}/shard0.pt')))
    for group,b in cached:
        assert b['ended'] and b['names']==names and b['layer']==M[m] and b['k']==k
        for a in group:
            assert b['values'][a]==li['attrs'][a]['values'] and basis[a].is_file()
            assert torch.isfinite(b['logp'][a]).all()
    return li,basis,names,cached

import numpy as np,sys,datetime
attrs=A+[I]
def ks(m):
    rows=list(csv.DictReader((WIDTHS).open()))
    assert len(rows)==63
    t={a:[int(r['k_selected']) for r in rows if r['attribute']==a and r['model']==m] for a in attrs}
    assert all(len(v)==3 and len(set(v))==1 for v in t.values())
    return {a:(v[0],) for a,v in t.items()}
def rows_for(a,vals,m):
    return [('none',0,-1)]+[('replace',src,i) for src in attrs if SEED != 0 or src != a for i in range(len(vals[src]))]
def layout(m):
    li,basis,names,cache=packet(m,20)
    vals={a:li['attrs'][a]['values'] for a in attrs}
    rows={a:rows_for(a,vals,m) for a in attrs}
    return li,basis,names,cache,vals,rows

def validate(m,z,n):
    li,basis,names,cache,vals,rows=layout(m)
    assert z['names']==names[:n] and z['k']==ks(m) and z['layer']==M[m] and z['rows']==rows and z['values']==vals and z['model']==m and z['seed']==SEED
    for a in attrs:
        lp=z['logp'][a]
        assert lp.shape==(n,len(rows[a]),len(vals[a])) and torch.isfinite(lp).all()
    assert z['ended']==(n==100)

def report(m):
    z=read(D/(m+'.pt'));n=len(z['names']);validate(m,z,n)
    base=read(D.parent/'selected_direct'/(m+'.pt')) if SEED == 0 else None
    if base is not None:
        assert base['ended'] and base['names'][:n]==z['names'] and base['values']==z['values'] and base['layer']==M[m]
    out=[]
    for a in attrs:
        k=ks(m)[a][0];v=z['values'][a]
        orig=(base['logp'][a][:n,0] if base is not None else z['logp'][a][:,0]).argmax(-1)
        targets=torch.arange(len(v));mask=orig[:,None]!=targets
        assert int(mask.sum())==n*(len(v)-1)
        for b in attrs:
            if SEED == 0 and b == a:
                ids=[base['rows'][a].index(('replace',k,i)) for i in range(len(v))]
                ok=base['logp'][a][:n,ids].argmax(-1)==targets
            else:
                ids=[z['rows'][b].index(('replace',a,i)) for i in range(len(v))]
                top=z['logp'][b].argmax(-1)
                ok=top[:,ids]==(targets if b==a else top[:,[0]])
            out.append([m,n,a,b,k,int(ok[mask].sum()),int(mask.sum()),100*ok[mask].double().mean().item(),int(ok.sum()),ok.numel()])
    p=D/(m+'.csv');tmp=p.with_suffix('.tmpcsv')
    with tmp.open('w',newline='') as f:
        w=csv.writer(f);w.writerow('model n source question k hits trials pct all_hits all_trials'.split());w.writerows(out)
    tmp.replace(p)
    print('verified',m,n,'hit/retained', [np.mean([x[7] for x in out if (x[2]==x[3])==diag]) for diag in [True,False]])
    return n

def run(m):
    assert single_gpu_visible()
    torch.cuda.set_per_process_memory_fraction(.45)
    from common import lm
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
        i=1
        for src in attrs:
            if SEED == 0 and src == a: continue
            k=widths[src][0]
            nxt=i+len(vals[src])
            left,right=max(i,begin),min(nxt,stop)
            if left<right:
                sl=slice(left-begin,right-begin)
                x=h[sl,pos[-1]].double()
                u=V[src,k]
                h[sl,pos[-1]]=(replace_coordinates(x,mu_last.double(),u,C[src,k][left-i:right-i])).to(h.dtype)
            i=nxt
        assert i==batch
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
    logp={a:torch.full((100,len(rows[a]),len(vals[a])),float('nan')) for a in attrs}
    offset=0
    if dest.exists():
        z=read(dest);offset=len(z['names']);validate(m,z,offset)
        for a in attrs:logp[a][:offset]=z['logp'][a]
    with torch.no_grad():
        for j in range(offset,100):
            base=alone_ids(names[j])
            for a in attrs:
                ids=prompt(names[j],a)
                assert ids[:len(base)]==base
                batch=len(rows[a])
                size=min(batch,max(10, int(os.getenv("TOKEN_BUDGET","6700"))//len(ids)))
                p=torch.cat([option_logps(ids,opts[a],list(range(start,len(base))),lo,min(batch,lo+size)) for lo in range(0,batch,size)])
                assert torch.isfinite(p).all()
                logp[a][j]=p
            if j>=offset:
                tmp=dest.with_suffix('.tmp')
                torch.save(dict(model=m,names=names[:j+1],k=ks(m),layer=d,seed=SEED,values=vals,rows=rows,ended=j==99,logp={a:v[:j+1].clone() for a,v in logp.items()}),tmp)
                tmp.replace(dest)
                if j==offset or (j+1)%10==0:report(m)
                print(datetime.datetime.now(),m,j+1,'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2))
    handle.remove()

if __name__=='__main__':
    m=sys.argv[1]
    if m=='check':
        for model in M:
            *_,rows=layout(model)
            print(model,{a:len(r) for a,r in rows.items()})
        print([ks(model) for model in M])
    else:
        assert m in M
        dest=D/(m+'.pt')
        if not dest.exists() or not read(dest)['ended']:run(m)
        assert report(m)==100
