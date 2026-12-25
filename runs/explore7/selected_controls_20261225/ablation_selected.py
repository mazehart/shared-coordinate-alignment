"""Matched selected-k removal, preserving difference_readout's full-option scoring.
Original six attributes, three 100-name draws, same fitting candidate sets.
Reuse completed original tensor rows at exactly matching rank, never interpolate.
GPU execution is explicit; --check and --report are CPU-only.
"""
import argparse, csv, os, sys, statistics as st
from pathlib import Path
from common import HERE,MODELS,SIX,LAYERS,load,widths,retention,deletion_rows
import torch

class Experiment:
    def __init__(self,R,m):
        self.R=Path(R);self.m=m;self.d=LAYERS[m];self.k={a:widths()[m,a][0] for a in SIX}
        self.meta=load(self.R/'lre_six_20261223'/'inputs'/f'{m}.json');assert self.meta['layer']==self.d
        self.basis=(self.R/self.meta['reference_file']).parent;self.li=load(self.basis/'list.json')
        self.old=self.R/'name_single_20261223_s012'/f'{m}_difference_readout';self.plan=load(self.old/'plan.json');self.names=self.meta['attrs']['country']['test']
        assert self.names==sum(self.plan['seeds'],[]) and len(self.names)==300 and len(set(self.names))==294
        self.draws=[]
        for s in range(3):
            z=torch.load(self.old/f'seed{s}/shard0.pt',map_location='cpu',weights_only=True)
            assert z['ended'] and z['layers']==[self.d] and z['names']==self.names[100*s:100*(s+1)]
            for a in SIX:
                assert z['values'][a]==self.meta['attrs'][a]['values']==self.li['attrs'][a]['values']
                assert torch.isfinite(z['logp'][a]).all()
            self.draws.append(z)
        self.rows={a:deletion_rows(a,self.k[a],self.d) for a in SIX}
        self.cached={a:all(all(r in z['rows'] for r in self.rows[a]) for z in self.draws) for a in SIX}
    def check(self):
        print(self.m,'ranks',self.k,'all-three-draw cached',self.cached,flush=True)
        for a,k in self.k.items():
            z=torch.load(self.basis/f'{a}.pt',map_location='cpu',weights_only=True)
            assert z['dirs'][self.d].shape[1]>=k
            assert z['values']==self.li['attrs'][a]['values']
        # Reproduce the old published fixed-20 retention exactly from the same cache.
        old20=[]
        for a in SIX:
            for s,z in enumerate(self.draws):
                h=z['logp'][a];base=h[:,0].numpy()
                old20.append([retention(base,h[:,z['rows'].index((r,self.d,20))].numpy()) for r in (a,'random','variance')])
        print('fixed20 mean',list(map(st.mean,zip(*old20))),flush=True)
    def existing(self,a,s):
        z=self.draws[s]; idx=[z['rows'].index(r) for r in self.rows[a]]
        return z['logp'][a][:,idx].double()
    def checkpoint(self,folder,a,n):
        import hashlib
        return folder/a/(hashlib.sha256(n.encode()).hexdigest()+'.pt')
    def get(self,folder,a,s):
        if self.cached[a]:return self.existing(a,s)
        rows=[]
        for n in self.draws[s]['names']:
            p=self.checkpoint(folder,a,n);z=torch.load(p,map_location='cpu',weights_only=True)
            assert z['name']==n and z['model']==self.m and z['rows']==self.rows[a] and z['values']==self.li['attrs'][a]['values']
            assert z['logp'].shape==(4,len(z['values'])) and torch.isfinite(z['logp']).all();rows.append(z['logp'])
        return torch.stack(rows).double()
    def report(self,folder):
        rows=[]
        for a in SIX:
            for s in range(3):
                h=self.get(folder,a,s).numpy();base=h[:,0];z=self.draws[s]
                # For recalculated rows, compare untouched original scores separately.
                err=abs(base-z['logp'][a][:,0].numpy()).max()
                assert err<.15,(self.m,a,s,err)
                rows.append(dict(model=self.m,attribute=a,seed=s,k=self.k[a],n=len(h),attribute_R=retention(base,h[:,1]),random_R=retention(base,h[:,2]),variance_R=retention(base,h[:,3]),cache_reused=self.cached[a],baseline_max_abs=float(err)))
        p=folder/'retention_selected.csv';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        print('selected mean',*[st.mean(r[q] for r in rows) for q in ('attribute_R','random_R','variance_R')])

    @torch.inference_mode()
    def run(self,folder):
        assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-'), 'Explicit GPU UUID required'
        sys.path.insert(0,str(Path.home()/'projects/persona_check/tools'));import lm
        assert hasattr(lm,'start'), lm.__file__
        torch.cuda.set_per_process_memory_fraction(float(os.environ.get('CAP','.50')))
        tok,model=lm.load(self.m,'float32');dev=model.device;d=self.d
        names_all=[q['name'] for q in load(self.R.parent/'configs'/'pantheon_unique_names.json')]
        enc=lambda s:tok(s,add_special_tokens=False)['input_ids']; prefix=lm.start(tok);start=len(enc(prefix));alone=lambda n:enc(prefix+' '+n)
        # Same inventory, token positions, pooled means, float64 covariance and 200-column random draw as original.
        S=[];early_sum=torch.zeros(model.config.hidden_size,dtype=torch.float64,device=dev);early_n=0
        for i in range(0,len(names_all),64):
            ids=[alone(n) for n in names_all[i:i+64]];width=max(map(len,ids));b=torch.tensor([x+[0]*(width-len(x)) for x in ids],device=dev)
            h=model.model(b,output_hidden_states=True,use_cache=False).hidden_states[d]
            end=torch.tensor([len(x)-1 for x in ids],device=dev);S.append(h[torch.arange(len(ids),device=dev),end].float())
            pos=torch.arange(width,device=dev);earlier=h[(pos>=start)&(pos<end[:,None])];early_sum+=earlier.double().sum(0);early_n+=len(earlier)
        X=torch.cat(S);ev,vec=torch.linalg.eigh(torch.cov(X.double().T));pin=ev.clamp(min=0)<1e-3*ev.max();Q=vec[:,~pin].float()
        assert Q.shape[1]>=200
        last=X.mean(0);early=(early_sum/max(early_n,1)).float()
        gen=torch.Generator(device='cpu').manual_seed(d);rnd=Q@torch.linalg.qr(torch.randn(Q.shape[1],200,generator=gen,dtype=torch.float64))[0].float().to(dev);var=vec.flip(1).float();del X,S,ev,vec,Q
        active=None
        def hook(module,inputs,output):
            if active is None:return output
            pos,mats=active;h=(output[0] if isinstance(output,tuple) else output).clone()
            for j,M in enumerate(mats,1):
                for ps,mu in ((pos[:-1],early),(pos[-1:],last)):
                    if ps:
                        x=h[j,ps].float();h[j,ps]=(x-((x-mu)@M)@M.T).to(h.dtype)
            return (h,)+output[1:] if isinstance(output,tuple) else h
        handle=model.model.layers[d-1].register_forward_hook(hook)
        def score(ids,pos,mats,opts):
            nonlocal active
            active=pos,mats
            try:out=model.model(torch.tensor([ids]*4,device=dev),use_cache=True)
            finally:active=None
            cache=out.past_key_values;first=model.lm_head(out.last_hidden_state[:,-1]).log_softmax(-1);res=[]
            for t in opts:
                lp=first[:,t[0]].clone()
                if len(t)>1:
                    o=model.model(torch.tensor([t[:-1]]*4,device=dev),past_key_values=cache,use_cache=True)
                    lp+=model.lm_head(o.last_hidden_state).log_softmax(-1)[:,torch.arange(len(t)-1,device=dev),torch.tensor(t[1:],device=dev)].sum(1);cache.crop(-(len(t)-1))
                res.append(lp.cpu())
            return torch.stack(res,dim=1)
        try:
            for a in SIX:
                if self.cached[a]:continue
                k=self.k[a];spec=self.li['attrs'][a];vals=spec['values'];opts=[enc(' '+v) for v in vals];assert all(opts)
                basis=torch.load(self.basis/f'{a}.pt',weights_only=True,map_location='cpu')['dirs'][d].double();attr=torch.linalg.qr(basis)[0][:,:k].float().to(dev)
                mats=(attr,rnd[:,:k],var[:,:k]);assert all(M.shape[1]==k for M in mats)
                for i,n in enumerate(dict.fromkeys(self.names)):
                    p=self.checkpoint(folder,a,n);p.parent.mkdir(parents=True,exist_ok=True)
                    if p.exists():
                        z=torch.load(p,map_location='cpu',weights_only=True);assert z['name']==n and z['model']==self.m and z['rows']==self.rows[a] and z['values']==vals and torch.isfinite(z['logp']).all();continue
                    base=alone(n);ids=enc(prefix+' '+n+f"\nQ: {spec['wording']} {spec['how']}\nA:");assert ids[:len(base)]==base
                    pos=list(range(start,len(base)));h=score(ids,pos,mats,opts);assert torch.isfinite(h).all() and h.shape==(4,len(vals))
                    if i==0:
                        # Cached full-option scoring must match a direct forward, with and without deletion.
                        for j,t in enumerate(opts[:6]):
                            active=pos,mats
                            try:out=model.model(torch.tensor([ids+t]*4,device=dev),use_cache=False).last_hidden_state[:,len(ids)-1:len(ids)-1+len(t)]
                            finally:active=None
                            exact=model.lm_head(out).log_softmax(-1)[:,torch.arange(len(t),device=dev),torch.tensor(t,device=dev)].sum(1).cpu()
                            assert (h[:,j]-exact).abs().max()<.1,(a,j,h[:,j],exact)
                    z=dict(name=n,model=self.m,rows=self.rows[a],values=vals,logp=h);tmp=p.with_suffix('.tmp');torch.save(z,tmp);tmp.replace(p)
                    if (i+1)%10==0:print(self.m,a,i+1,flush=True)
        finally:handle.remove()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('model',choices=MODELS);p.add_argument('--runs',type=Path,default=HERE.parents[1]);p.add_argument('--out',type=Path);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--check',action='store_true');g.add_argument('--run',action='store_true');g.add_argument('--report',action='store_true');args=p.parse_args()
    torch.set_num_threads(4);e=Experiment(args.runs,args.model);folder=args.out or HERE/'ablation'/args.model
    if args.check:e.check()
    elif args.report:e.report(folder)
    else:e.run(folder)
