"""Only Industry. Original domain two-order format. Run as industry_7/qa on norya."""
import sys,os,time,json
from pathlib import Path
import torch
HERE=Path(__file__).resolve().parent
RUNS=HERE.parents[1]
sys.path.insert(0,str(RUNS.parent/'src'))
from sca import lm
INDUSTRIES=['Activism','Business','Companions','Computer Science','Dance','Design','Engineering','Explorers','Film and Theatre','Fine Arts','Government','History','Individual Sports','Invention','Language','Law','Math','Media Personality','Medicine','Military','Music','Natural Sciences','Outlaws','Philosophy','Religion','Social Sciences','Team Sports']
wordings=['Which of these industries does this person belong to: '+', '.join(order)+'?' for order in (INDUSTRIES,INDUSTRIES[::-1])]
how='Answer with the industry only.'
def load(path):return json.loads(path.read_text())
def save(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False)+'\n')
    temp.replace(path)
def main(m,batch):
    meta=load(RUNS/'lre_six_20261223'/'inputs'/(m+'.json'))
    ref=[r['name'] for r in load(RUNS/meta['reference_file'])['people']]
    test=meta['attrs']['domain']['test']
    assert len(set(ref))==len(ref)==3000 and len(set(test))==294 and not set(ref).intersection(test)
    assert all(d['test']==test for d in meta['attrs'].values())
    names=ref+list(dict.fromkeys(test))
    root=HERE/m
    root.mkdir(exist_ok=True)
    path=root/'all.json'
    facts=dict(industry=dict(wordings=wordings,how=how))
    out=dict(tool='industry_qa.py',model=m,facts=facts,answers={},ended=False)
    if path.exists():
        out=load(path)
        assert out['facts']==facts and list(out['answers'])==names[:len(out['answers'])]
        if out['ended']:
            assert len(out['answers'])==len(names)
            return
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and ',' not in os.environ['CUDA_VISIBLE_DEVICES']
    torch.cuda.set_per_process_memory_fraction(0.45,0)
    tok,model=lm.load(m,'float32')
    tok.padding_side='left'
    def ask(labels):
        texts=[(tok.bos_token or '\n')+' '+n+f'\nQ: {w} {how}\nA:' for n in labels for w in wordings]
        enc=tok(texts,add_special_tokens=False,return_tensors='pt',padding=True).to(model.device)
        with torch.no_grad(): got=model.generate(**enc,max_new_tokens=12,do_sample=False,pad_token_id=tok.pad_token_id)
        return [tok.decode(g[enc['input_ids'].shape[1]:],skip_special_tokens=True).split('\n')[0].strip().rstrip('.').strip() for g in got]
    t=time.monotonic();start=len(out['answers'])
    i=start
    while i<len(names):
        chunk=names[i:i+batch]
        try: replies=ask(chunk)
        except torch.cuda.OutOfMemoryError:
            if batch<=1:raise
            batch//=2
            print('Retry at batch',batch,flush=True)
            continue
        assert len(replies)==2*len(chunk)
        for j,n in enumerate(chunk):out['answers'][n]={'industry':replies[2*j:2*j+2]}
        i+=len(chunk)
        out['ended']=i==len(names)
        save(path,out)
        print(m,i,len(names),round(time.monotonic()-t,2),round(torch.cuda.max_memory_allocated()/2**30,2),replies[:2],flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
