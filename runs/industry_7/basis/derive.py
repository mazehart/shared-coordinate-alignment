from pathlib import Path
src=Path('subspace_even_llama-8b_20261119_01/script.py').read_text()
s=src[src.index('import argparse'):]
s=s.replace("os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)","assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and chr(44) not in os.environ['CUDA_VISIBLE_DEVICES']")
s=s.replace('    from sca import lm','    torch.cuda.set_per_process_memory_fraction(.45)\n    from sca import lm')
s=s.replace('range(0, len(names), 256)','range(0, len(names), 64)').replace('i + 256','i + 64')
s=s.replace('    for i, p in enumerate(people):','''    assert len(L)==1
    import time
    t0=time.monotonic()
    for i, p in enumerate(people):''')
s=s.replace('out = model.model(inputs_embeds=emb, output_hidden_states=True)','out = model.model(inputs_embeds=emb, output_hidden_states=True,use_cache=False)')
s=s.replace("if i % 100 == 0:",'if i % 25 == 0:').replace("print(i, p['name']", "print(i,round(time.monotonic()-t0,1),round(torch.cuda.max_memory_allocated()/2**30,1),p['name']")
s=s.replace("torch.save(keep, args.out + '.pt')","torch.save(keep, args.out + '.tmp')\n    os.replace(args.out + '.tmp',args.out + '.pt')")
s='"""Industry using original attribute gradients. Only the selected block requires a derivative."""\n'+s
Path('basis.py').write_text(s)
w=Path('name_write_six_20261223/llama-8b_5/run.py').read_text()
w=w[w.index('import argparse'):]
w=w.replace("    from sca import lm","    torch.cuda.set_per_process_memory_fraction(.45)\n    from sca import lm")
w=w.replace("    attrs = [a for a in li['attrs'] if a!='year']; assert len(attrs)==6","    attrs = ['industry']")
w=w.replace('range(0, len(texts), 256)','range(0, len(texts), 64)').replace('i + 256','i + 64')
w=w[:w.index("    if args.model=='llama-8b'")]+w[w.index('    for i, n in enumerate(people):'):]
w=w.replace("    for i, n in enumerate(people):","""    if os.path.isfile(args.out):
        prev=torch.load(args.out,map_location='cpu',weights_only=True)
        start_row=len(prev['names'])
        assert prev['names']==people[:start_row] and prev['layer']==d and prev['k']==K
        assert prev['values']==vals and prev['rows']==rows
        logp['industry'][:start_row]=prev['logp']['industry']
    for i, n in enumerate(people):""")
Path('write.py').write_text('"""Original carrier intervention restricted to industry."""\n'+w)
