"""Create the standalone Industry-only RAVEL extension from this project's frozen adapters."""
from pathlib import Path
out=Path(__file__).resolve().parent
root=out.parent
def patch(src, dst, changes):
    text=(root/src).read_text()
    for before, after, count in changes:
        assert text.count(before)==count, before
        text=text.replace(before,after)
    compile(text,dst,"exec")
    (out/dst).write_text(text)

patch("upstream/ravel/scripts/train_intervention.py","industry_train.py",[
    ("  tb_writer.flush()", """    # Save each completed epoch separately without changing the optimizer.
    from pathlib import Path
    rotation = next(iter(intervenable.interventions.values()))[0]
    target = Path(config['log_dir']).parent / f'epoch{epoch+1}.pt'
    tmp = target.with_suffix('.part')
    torch.save(rotation.state_dict(), tmp)
    tmp.replace(target)
    tb_writer.flush()
  tb_writer.flush()""",1)])
patch("mdas512.py","mdas_industry.py",[
    ("on the six fixed-name tasks","for Industry with six unchanged attributes",1),
    ("ROOT=Path(__file__).resolve().parent", """EXT=Path(__file__).resolve().parent
ROOT=EXT.parent
sys.path[:0]=[str(EXT),str(ROOT)]""",1),
    ("from train_intervention import","from industry_train import",1),
    ("len(iso)==5","len(iso)==6",1),
    ("Path('mdas512')","(EXT/'mdas512')",2),
    ("meta=json.loads(Path('inputs',m+'.json').read_text())", """assert a=='industry'
    meta=json.loads((EXT/'inputs'/f'{m}.json').read_text())
    frozen=json.loads((EXT/'read5'/'pairs'/f'{m}.json').read_text())[a]
    assert len(meta['attrs'])==7 and len(frozen)==3""",1),
    ("    src,rval=cases['val']", """    for s,group in enumerate(frozen):
        src,raw=cases[str(s)]
        actual=[(k,r['entity'],r['source_entity'],r['label'].strip(),r['inv_label'].strip(),src.attr_prompt_to_split[r['source_split']][0])
                for k,rows in raw.items() for r in rows if src.attr_prompt_to_split[r['split']][0]==a]
        assert actual==[(r['split'],r['base'],r['source'],r['base_answer'],r['written_value'],r['source_question']) for r in group] and actual
    src,rval=cases['val']""",1),
    ("        save(result,out/f'seed{s}.json')", """        actual=[dict(r,split=k) for k,rows in result['rows'].items() for r in rows if r['target']]
        assert len(actual)==len(frozen[int(s)]) and all(all(row[k]==v for k,v in pair.items()) for pair,row in zip(frozen[int(s)],actual))
        save(result,out/f'seed{s}.json')""",1)])
patch("read5/ravel_pairs.py","freeze_industry.py",[
    ("default=Path(__file__).resolve().parent/'pairs'","default=Path(__file__).resolve().parent/'read5'/'pairs'",1),
    ("import mdas512 as md","import mdas_industry as md",1),
    ("meta=read(root/'inputs'/f'{model}.json')","meta=read(md.EXT/'inputs'/f'{model}.json')",1),
    ("old=root/'mdas512'/model","old=md.EXT/'mdas512'/model",1),
    ("and len(pairs)==6","""and len(pairs)==7
    d=meta['attrs']['industry']
    md_key,src,_=next(md.pair_sets(meta,tok,refs,vl))
    loc=md.locations(tok,md.source(meta,tok,{**refs,**vl},d['test'],{n:refs[d['val'][0]] for n in d['test']}))
    assert len(loc)==7
    md.seed(0)
    train=md.gen_train_split(src,str,md.valid,first_n=20000)
    assert all(train[a+'-train'] for a in meta['attrs'])
    assert all(row['entity'] not in vl and row['source_entity'] not in vl for rows in train.values() for row in rows)
    print('TRAIN',model,{k:len(v) for k,v in train.items()})
    pairs={'industry':pairs['industry']}""",1),
    ("    tmp.replace(dest)","""    if dest.exists():
        assert read(dest)==pairs
        tmp.unlink()
    else:tmp.replace(dest)""",1)])
