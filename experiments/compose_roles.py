"""Role construction on one fixed mean-name state; real providers only supply attribute strings."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import csv,json,os,sys,random,statistics as st
from pathlib import Path
from method.coordinates import contribution
import torch
from experiments import role_reference as ref
ROOT=artifact('explore7/profile_reference_selected')
SEED=int(os.environ.get('SCA_SEED','0'))
assert SEED in (0,1,2)
if SEED: ROOT=artifact(f'explore7/role_rep{SEED}')
M,A,N,PROJECT=ref.M,ref.A,ref.N,ref.PROJECT

def check():
    for m in M:
        old,paths,z,targets,_=ref.plan(m);assert len(targets)==100
        print('CHECK',m,ref.widths(m),len(targets))

def choose_placeholder(tok,prefix,suffixes):
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    p=encode(prefix)
    # Fixed, non-person string; choose from deterministic placeholders only by token boundary.
    for placeholder in ('X','-','?','0','*'):
        ids=encode(prefix+' '+placeholder)
        if len(ids)==len(p)+1 and ids[:len(p)]==p and all(encode(prefix+' '+placeholder+s)[:len(ids)]==ids for s in suffixes):
            return placeholder,len(ids)-1
    raise ValueError('no fixed one-token placeholder matches all prompt prefixes')

@torch.inference_mode()
def run(m):
    assert single_gpu_visible()
    from common import lm
    torch.cuda.set_per_process_memory_fraction(.55)
    old,paths,z,targets,_=ref.plan(m);k=ref.widths(m);d=M[m]
    tok,model=lm.load(m,'float32');dev=model.device
    enc=lambda s:tok.encode(s,add_special_tokens=False)
    prefix=lm.start(tok);ph,pos=choose_placeholder(tok,prefix,list(old['prompts'].values()))
    print('fixed placeholder',repr(ph),'position',pos,flush=True)
    meta=ref.load(ref.RUN/'lre_six_20261223/inputs'/f'{m}.json')
    names=[x['name'] for x in ref.load(ref.RUN/meta['reference_file'])['people']]
    assert len(names)==len(set(names))==3000
    def reps(texts):
        out=[]
        for i in range(0,len(texts),64):
            ids=[enc(prefix+' '+n) for n in texts[i:i+64]]
            width=max(map(len,ids));b=torch.tensor([x+[0]*(width-len(x)) for x in ids],device=dev)
            h=model.model(b,output_hidden_states=True,use_cache=False).hidden_states[d]
            out.append(h[torch.arange(len(ids),device=dev),torch.tensor([len(x)-1 for x in ids],device=dev)].double())
        return torch.cat(out)
    X=reps(names);mu=X.mean(0);lookup={n:i for i,n in enumerate(names)}
    if SEED != 0:
        # The original provider selection procedure, with the new seed.
        stops={i for i in range(len(tok)) if '\n' in tok.decode([i])}|{tok.eos_token_id}
        chosen=[];seen=set()
        for name in random.Random(SEED).sample(names,len(names)):
            base=enc(prefix+' '+name)
            if not all(enc(prefix+' '+name+v)[:len(base)]==base for v in old['prompts'].values()):continue
            inp=torch.tensor([enc(prefix+' '+name+old['prompts']['name'])],device=dev)
            gen=model.generate(inp,attention_mask=torch.ones_like(inp),max_new_tokens=24,do_sample=False,pad_token_id=tok.eos_token_id)[0,inp.shape[1]:].tolist()
            ans=[]
            for t in gen:
                if t in stops:break
                ans.append(t)
            word=tok.decode(ans).strip()
            if not word or word in seen:continue
            chosen.append(name);seen.add(word)
            if len(chosen)==N:break
        assert len(chosen)==N
        targets=chosen
        profiles=[{} for _ in targets]
        for a in A:
            vals=old['values'][a];opts=[enc(' '+v) for v in vals]
            prompts=[enc(prefix+' '+n+old['prompts'][a]) for n in targets]
            lp=torch.empty(N,len(vals))
            for ix in ref.batch(prompts):
                lp[ix]=ref.score(model,torch.tensor([prompts[i] for i in ix],device=dev),opts)
            for i,j in enumerate(lp.argmax(1).tolist()):profiles[i][a]=vals[j]
        old['rows']=[dict(profile=p) for p in profiles]
        (ROOT/f'{m}_providers.json').write_text(json.dumps(dict(seed=SEED,targets=targets,profiles=profiles),ensure_ascii=False))
    addition=torch.zeros((N,model.config.hidden_size),device=dev,dtype=torch.float64)
    for a in A:
        t=torch.load(paths[a],map_location='cpu',weights_only=True)
        U=t['dirs'][d][:,:k[a]].double().to(dev);pp=t['place'][d][:,:k[a]].double().to(dev)
        if pp.shape[1]<k[a]:
            raw=X[[lookup[n] for n in t['names']]]@U
            assert (raw[:,:pp.shape[1]]-pp).norm()/pp.norm()<.01
            pp=raw.half().double()
        pp=pp-pp.mean(0);vals=old['values'][a];H=reps(vals);C=(H-H.mean(0))@U
        scale=pp.square().sum(1).mean().sqrt()/C.square().sum(1).mean().sqrt()
        assert torch.isfinite(scale) and scale>0
        v=[vals.index(r['profile'][a]) for r in old['rows']]
        addition+=contribution(scale*C[v],U)
        print(m,a,k[a],'scale',float(scale),flush=True)
    assert torch.isfinite(addition).all()
    blank=mu.float();constructed=(mu+addition).float()
    assert constructed.shape==(N,model.config.hidden_size)
    print('same uniform blank from 3000 reference names for all',N,'mean addition norm',float(addition.norm(dim=1).mean()),flush=True)
    dest=ROOT/m;dest.mkdir(exist_ok=True)
    out={}
    # Same visible prompt, same one-token position, same blank for every trial.
    # No sampled carrier or provider name is encoded in the forward pass.
    for a in A+['name']:
        f=dest/f'{a}.pt'; vals=old['values'][a] if a!='name' else targets
        suffix=old['prompts'][a];ids=enc(prefix+' '+ph+suffix)
        assert ids[:pos+1]==enc(prefix+' '+ph)
        opts=[enc(' '+v) for v in vals];assert all(opts)
        if f.is_file():
            r=torch.load(f,map_location='cpu',weights_only=True);assert r['widths']==k and r['placeholder']==ph;out[a]=r['scores'];continue
        result=torch.empty(N,2,len(vals))
        # One deterministic blank score; repeat across targets for paired summary.
        def run_group(ix,constructed_state):
            hstate=constructed_state
            active=True
            def hook(mod,inp,out):
                nonlocal active
                if not active:return out
                active=False;h=(out[0] if isinstance(out,tuple) else out).clone()
                h[:,pos]=hstate.to(h.dtype)
                return (h,)+out[1:] if isinstance(out,tuple) else h
            handle=model.model.layers[d-1].register_forward_hook(hook)
            try:
                return ref.score(model,torch.tensor([ids]*len(ix),device=dev),opts)
            finally:handle.remove()
        b=run_group([0],blank[None,:])
        result[:,0]=b.expand(N,-1)
        for i in range(0,N,16):
            ix=list(range(i,min(i+16,N)));result[ix,1]=run_group(ix,constructed[ix])
        assert torch.isfinite(result).all()
        assert torch.equal(result[:,0],result[0,0].expand_as(result[:,0]))
        ref.save(f,dict(widths=k,placeholder=ph,scores=result));out[a]=result
        print(m,a,'complete',flush=True)
    win=torch.stack([out[a].argmax(-1)==torch.tensor([old['values'][a].index(q['profile'][a]) for q in old['rows']])[:,None] for a in A],-1)
    ranks=out['name'].argsort(dim=-1,descending=True,stable=True).argsort(dim=-1).diagonal(dim1=0,dim2=2).T+1
    assert ranks.shape==(100,2)
    metrics={}
    for j,cond in enumerate(['uniform_blank','constructed']):
        h=win[:,j];r=ranks[:,j]
        metrics[cond]=dict(mean_attributes=float(h.sum(-1).double().mean()),all_seven=int(h.all(-1).sum()),**{f'R@{v}':int((r<=v).sum()) for v in [1,5,10]},MRR=float(r.double().reciprocal().mean()),median_rank=st.median(r.tolist()))
    summary=dict(model=m,seed=SEED,widths=k,protocol='single fixed placeholder; full mean of 3000 reference name states plus additive isolated attribute vectors',placeholder=ph,n=N,mean_addition_norm=float(addition.norm(dim=1).mean()),metrics=metrics,rank_improved=int((ranks[:,1]<ranks[:,0]).sum()),rows=[dict(index=i,hits=win[i].sum(-1).tolist(),ranks=ranks[i].tolist()) for i in range(N)])
    f=dest/'result.json';t=f.with_suffix('.tmp');t.write_text(json.dumps(summary,indent=2,allow_nan=False));t.replace(f)
    print(json.dumps({q:v for q,v in summary.items() if q!='rows'}),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    a=sys.argv[1]
    if a=='check':check()
    elif a=='summary':
        z=[ref.load(ROOT/m/'result.json') for m in M]
        assert all(x['n']==100 and len(x['rows'])==100 for x in z)
        (ROOT/'summary.json').write_text(json.dumps([{k:v for k,v in x.items() if k!='rows'} for x in z],indent=2));print('verified three models')
    else:run(a)
