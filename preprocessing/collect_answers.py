"""Generate the model’s own factual answers under the two original question wordings."""
from common.paths import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import argparse
import json
import os
from pathlib import Path

DOMAINS = ['Arts', 'Business & Law', 'Exploration', 'Humanities', 'Institutions', 'Public Figure', 'Science & Technology', 'Sports']
FACTS = dict(
    gender=(["What is this person's gender?", 'What gender is this person?'], 'Answer with one word.'),
    country=(['Which country was this person born in?', 'In which country was this person born?'], 'Answer with the country only.'),
    city=(['In which city was this person born?', "What is this person's city of birth?"], 'Answer with the city only.'),
    continent=(['On which continent was this person born?', "What is the continent of this person's birthplace?"], 'Answer with the continent only.'),
    occupation=(["What is this person's occupation?", "What was this person's profession?"], 'Answer with the occupation only.'),
    domain=(['Which of these domains does this person belong to: ' + ', '.join(DOMAINS) + '?',
             'Which of these domains does this person belong to: ' + ', '.join(DOMAINS[::-1]) + '?'], 'Answer with the domain only.'))
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='llama-8b')
    parser.add_argument('--names-file', default='configs/pantheon_unique_names.json')
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--count', type=int, default=0)
    parser.add_argument('--batch', type=int, default=16)
    parser.add_argument('--range', default='')
    parser.add_argument('--reverse', action='store_true')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(args.gpu))
    import torch
    from common import lm
    tok, model = lm.load(args.model, 'float32')
    tok.padding_side = 'left'
    dev = model.device
    names = [q['name'] for q in json.loads(Path(args.names_file).read_text())]
    part, parts = map(int, args.shard.split('/'))
    names = names[part::parts]
    names = names[: args.count] if args.count else names
    if args.range:                                                          # a slice of this shard's names (2026-11-19, two more cards started from the end)
        lo, hi = map(int, args.range.split(':'))
        names = names[lo:hi]
    if args.reverse:
        names = names[::-1]
    head = lambda n: lm.start(tok) + ' ' + n
    out = {}
    for i0 in range(0, len(names), args.batch):
        chunk = names[i0: i0 + args.batch]
        texts, keys = [], []
        for n in chunk:
            for a, (ws, how) in FACTS.items():
                for w_i, w in enumerate(ws):
                    texts.append(head(n) + f'\nQ: {w} {how}\nA:')
                    keys.append((n, a, w_i))
        replies = []
        for b0 in range(0, len(texts), 64):
            enc = tok(texts[b0: b0 + 64], add_special_tokens=False, return_tensors='pt', padding=True).to(dev)
            with torch.no_grad():
                got = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.pad_token_id)
            replies += [tok.decode(g[enc['input_ids'].shape[1]:], skip_special_tokens=True).split('\n')[0].strip().rstrip('.').strip() for g in got]
        for (n, a, w_i), r in zip(keys, replies):
            out.setdefault(n, {}).setdefault(a, [None, None])[w_i] = r
        print(i0 + len(chunk), chunk[0], {a: out[chunk[0]][a] for a in FACTS}, flush=True)
        args.out.write_text(json.dumps(dict(tool='all_answers.py', model=args.model, facts={a: dict(wordings=ws, how=how) for a, (ws, how) in FACTS.items()},
                                            answers=out, ended=i0 + len(chunk) >= len(names)), ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
