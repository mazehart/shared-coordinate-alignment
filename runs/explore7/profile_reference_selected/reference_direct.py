"""Joint direct SCA replacement at frozen k*, using exactly the archived 100 pairs."""
import csv,json,os,sys,math,statistics as st
from pathlib import Path
from collections import defaultdict
import torch
ROOT=Path(__file__).resolve().parent
RUN=Path(os.environ['SCA_PROJECT_ROOT']).expanduser()/'runs' if os.environ.get('SCA_PROJECT_ROOT') else ROOT.parents[1]
PROJECT=ROOT.parents[2]
M={'llama-8b':8,'qwen3-8b':13,'glm4-9b':15}
A=['gender','country','continent','occupation','domain','city','industry']
N=100
def load(p):return json.loads(p.read_text())
def widths(m):
    rows=list(csv.DictReader((ROOT.parents[2]/'parameters/selected_widths.csv').open()))
    w={}
    for a in A:
        r=[x for x in rows if x['model']==m and x['attribute']==a];assert len(r)==3
        k,={int(x['k_selected']) for x in r};assert 20<=k<=100;w[a]=k
    return w
def plan(m):
    old=load(RUN/'explore7/profile'/m/'result.json')
    assert old['k']==20 and old['seed']==0 and old['attrs']==A and old['layer']==M[m]
    meta=load(RUN/'lre_six_20261223/inputs'/f'{m}.json')
    basis=(RUN/meta['reference_file']).parent
    paths={a:(RUN/'industry_7/basis'/m if a=='industry' else basis)/f'{a}.pt' for a in A}
    targets=[x['target'] for x in old['rows']];carriers=[x['carrier'] for x in old['rows']]
    assert len(set(targets))==len(set(carriers))==N and not set(targets)&set(carriers)
    assert carriers==meta['attrs']['country']['test'][:N]
    assert all(x['candidate']==' '+x['target'] for x in old['rows'])
    assert all(x['profile'][a] in old['values'][a] for x in old['rows'] for a in A)
    states=torch.load(RUN/'explore7/profile'/m/'logp.pt',map_location='cpu',weights_only=True)
    for a in A:
        assert states['edited'][a].shape==(N,3,len(old['values'][a]))
        assert [old['values'][a][i] for i in states['target'][a].argmax(1).tolist()]==[x['profile'][a] for x in old['rows']]
        data=torch.load(paths[a],map_location='cpu',weights_only=True)
        assert data['dirs'][M[m]].shape[1]>=widths(m)[a] and data['values']==old['values'][a]
    assert states['name'].shape==(N,3,N)
    return old,paths,states,targets,carriers

def joint_delta(U,x,w,mu):
    """Minimum Euclidean displacement satisfying U^T(x'-mu)=w, or minimum residual if rank deficient."""
    B,S,Vh=torch.linalg.svd(U,full_matrices=False)
    keep=S>torch.finfo(S.dtype).eps*max(U.shape)*S.max()
    residual=w-(x-mu)@U
    delta=((residual@Vh[keep].T)/S[keep])@B[:,keep].T
    err=(x+delta-mu)@U-w
    return delta,err,int(keep.sum()),float(S[keep].min()),float(S.max())

def check():
    torch.manual_seed(9)
    u=torch.linalg.qr(torch.randn(20,7,dtype=torch.float64))[0]
    x=torch.randn(4,20,dtype=torch.float64);w=torch.randn(4,7,dtype=torch.float64);mu=torch.randn(20,dtype=torch.float64)
    d,e,r,_,_=joint_delta(u,x,w,mu)
    assert r==7 and e.abs().max()<1e-10
    assert torch.allclose(d,(w-(x-mu)@u)@u.T,atol=1e-10)
    u2=torch.cat([u,u[:,:2]],1);w2=torch.cat([w,w[:,:2]],1)
    d2,e,r,_,_=joint_delta(u2,x,w2,mu);assert r==7 and e.abs().max()<1e-10 and torch.allclose(d,d2,atol=1e-10)
    for m in M:
        old,paths,states,targets,carriers=plan(m); print('CHECK',m,widths(m),len(targets),flush=True)

def batch(ids,limit=12):
    groups=defaultdict(list)
    for i,x in enumerate(ids):groups[len(x)].append(i)
    for g in groups.values():
        for i in range(0,len(g),limit):yield g[i:i+limit]

@torch.inference_mode()
def score(model,ids,opts):
    dev=ids.device
    o=model.model(ids,use_cache=True);cache=o.past_key_values
    first=model.lm_head(o.last_hidden_state[:,-1]).log_softmax(-1)
    result=first[:,[t[0] for t in opts]].clone()
    for j,t in enumerate(opts):
        if len(t)==1:continue
        sub=model.model(torch.tensor([t[:-1]]*len(ids),device=dev),past_key_values=cache,use_cache=True)
        result[:,j]+=model.lm_head(sub.last_hidden_state).log_softmax(-1)[:,torch.arange(len(t)-1,device=dev),torch.tensor(t[1:],device=dev)].sum(1)
        cache.crop(-(len(t)-1))
    assert torch.isfinite(result).all()
    return result.cpu()

def save(p,z):
    t=p.with_suffix('.tmp');torch.save(z,t);t.replace(p)

@torch.inference_mode()
def run(m):
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-')
    sys.path.insert(0,str(PROJECT/'src')); from sca import lm; assert hasattr(lm,'start')
    torch.cuda.set_per_process_memory_fraction(.55)
    old,paths,z,targets,carriers=plan(m);k=widths(m);d=M[m]
    tok,model=lm.load(m,'float32');dev=model.device;enc=lambda x:tok.encode(x,add_special_tokens=False)
    pre=lm.start(tok);alone=lambda n:enc(pre+' '+n)
    names=[x['name'] for x in load(RUN.parent/'configs/pantheon_unique_names.json')]
    def reps(texts):
        out=[]
        for i in range(0,len(texts),64):
            ids=[alone(n) for n in texts[i:i+64]];n=max(map(len,ids));h=model.model(torch.tensor([u+[0]*(n-len(u)) for u in ids],device=dev),output_hidden_states=True,use_cache=False).hidden_states[d]
            out.append(h[torch.arange(len(ids),device=dev),torch.tensor([len(u)-1 for u in ids],device=dev)].double())
        return torch.cat(out)
    X=reps(names);mu=X.mean(0);lookup={n:i for i,n in enumerate(names)};U=[];W=[];scales={}
    for a in A:
        t=torch.load(paths[a],map_location='cpu',weights_only=True);V=t['dirs'][d][:,:k[a]].double().to(dev);pp=t['place'][d][:,:k[a]].double().to(dev)
        if pp.shape[1]<k[a]:
            raw=X[[lookup[n] for n in t['names']]]@V
            assert (raw[:,:pp.shape[1]]-pp).norm()/pp.norm()<.01
            pp=raw.half().double()
        pp=pp-pp.mean(0);vals=old['values'][a];H=reps(vals);C=(H-H.mean(0))@V
        scale=pp.square().sum(1).mean().sqrt()/C.square().sum(1).mean().sqrt();assert torch.isfinite(scale) and scale>0
        scales[a]=float(scale);U.append(V);W.append(scale*C[[vals.index(q['profile'][a]) for q in old['rows']]])
    U=torch.cat(U,1);W=torch.cat(W,1);Xc=X[[lookup[n] for n in carriers]]
    # Solve once per recipient. The concatenated frame need not be mutually orthogonal.
    delta,err,rank,smin,smax=joint_delta(U,Xc,W,mu)
    rel=float(err.norm()/W.norm().clamp_min(1e-12));name_norm=float((Xc-mu).norm(dim=1).mean());shift=float(delta.norm(dim=1).mean())
    print('JOINT',m,'rank',rank,'width',U.shape[1],'sigma_min',smin,'sigma_max',smax,'relative_residual',rel,'mean_shift',shift,'mean_centered_norm',name_norm,flush=True)
    assert torch.isfinite(delta).all()
    # Recheck the actual float32 edited state, not just the float64 solution.
    achieved=((Xc+delta).float().double()-mu)@U
    actual=float((achieved-W).norm()/W.norm().clamp_min(1e-12))
    print('float32 relative coordinate error',actual,flush=True)
    del X
    dest=ROOT/m;dest.mkdir(exist_ok=True);out={}
    for a in A+['name']:
        f=dest/f'{a}.pt'
        if f.exists():
            p=torch.load(f,map_location='cpu',weights_only=True);assert p['widths']==k;out[a]=p['scores'];continue
        suffix=old['prompts'][a];ids=[enc(pre+' '+n+suffix) for n in carriers]
        assert all(u[:len(alone(n))]==alone(n) for u,n in zip(ids,carriers))
        vals=old['values'][a] if a!='name' else targets
        opts=[enc(' '+v) for v in vals];assert all(opts)
        lp=torch.empty((N,2,len(opts)),dtype=torch.float32)
        for ix in batch(ids):
            end=[len(alone(carriers[i])) for i in ix]
            t=torch.tensor([ids[i] for i in ix],device=dev).repeat_interleave(2,dim=0)
            active=True
            def hook(mod,inp,out):
                nonlocal active
                if not active:return out
                active=False;h=(out[0] if isinstance(out,tuple) else out).clone()
                j=torch.arange(len(ix),device=dev);pos=torch.tensor([v-1 for v in end],device=dev)
                base=h[2*j+1,pos].double()
                # Same source state as isolated name due to causal attention.
                assert torch.allclose(base,Xc[ix],atol=.01,rtol=.001)
                h[2*j+1,pos]=(base+delta[ix]).to(h.dtype)
                return (h,)+out[1:] if isinstance(out,tuple) else h
            handle=model.model.layers[d-1].register_forward_hook(hook)
            try:lp[ix]=score(model,t,opts).reshape(len(ix),2,-1)
            finally:handle.remove()
        archived=z['name'][:,0] if a=='name' else z['edited'][a][:,0]
        max_err=(lp[:,0]-archived).abs().max().item();assert max_err<.15,(a,max_err)
        print(m,a,'complete; intact score error',max_err,flush=True)
        save(f,dict(widths=k,scores=lp));out[a]=lp
    win=torch.stack([out[a].argmax(-1)==torch.tensor([old['values'][a].index(q['profile'][a]) for q in old['rows']])[:,None] for a in A],-1)
    ranks=out['name'].argsort(dim=-1,descending=True,stable=True).argsort(dim=-1).diagonal(dim1=0,dim2=2).T+1
    assert ranks.shape==(100,2)
    metrics={}
    for j,cond in enumerate(['intact','direct_joint']):
        h=win[:,j];r=ranks[:,j]
        metrics[cond]=dict(mean_attributes=float(h.sum(-1).double().mean()),all_seven=int(h.all(-1).sum()),**{f'R@{v}':int((r<=v).sum()) for v in [1,5,10]},MRR=float(r.double().reciprocal().mean()),median_rank=st.median(r.tolist()))
    result=dict(model=m,widths=k,protocol='simultaneous minimum-norm direct replacement; no reset',n=N,rank=rank,total_width=U.shape[1],sigma_min=smin,sigma_max=smax,relative_residual=rel,float32_relative_residual=actual,mean_delta_norm=shift,mean_centered_norm=name_norm,metrics=metrics,rank_improved=int((ranks[:,1]<ranks[:,0]).sum()),rows=[dict(index=i,hits=win[i].sum(-1).tolist(),ranks=ranks[i].tolist()) for i in range(N)])
    f=dest/'result.json';t=f.with_suffix('.tmp');t.write_text(json.dumps(result,indent=2,allow_nan=False));t.replace(f)
    print(json.dumps({q:v for q,v in result.items() if q!='rows'}),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    action=sys.argv[1]
    if action=='check':check()
    elif action=='summary':
        rows=[load(ROOT/m/'result.json') for m in M];assert all(x['n']==100 and len(x['rows'])==100 for x in rows);(ROOT/'summary.json').write_text(json.dumps([{k:v for k,v in x.items() if k!='rows'} for x in rows],indent=2));print('verified three models')
    else:run(action)
