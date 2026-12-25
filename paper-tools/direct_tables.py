"""Build the matched writing and reading-width tables (Python standard library).

Run python3 direct_tables.py for the available baselines and reading results.
To include verified direct replacements, use --direct DIR --pairs LRE_DIR.
Each DIR/<model>/<attribute>/<seed>.json holds model, attribute, seed, layer,
k (the reference-selected width), operation="replace", ended=true, and rows in the original pair order.
Each row contains the complete source pair fields plus pred_candidate.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import re
import zipfile
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
MODELS = {'llama-8b': 8, 'qwen3-8b': 13, 'glm4-9b': 15}
ATTRS = dict(country='Birth country', city='Birth city', continent='Birth continent',
             occupation='Occupation', industry='Industry', domain='Occ. domain', gender='Gender')
METHODS = ['RAVEL', 'LRE', 'Ours']
SEEDS = range(3)


def read_csv(filename):
    with (ROOT / filename).open(newline='') as f:
        return list(csv.DictReader(f))


def direct_scores(args, model, attr, counts, selected_k):
    if args.direct is None:
        group=sorted([x for x in read_csv('direct_data/paired_scores.csv') if x['model']==model and x['attribute']==attr],key=lambda x:int(x['seed']))
        assert [int(x['seed']) for x in group]==[0,1,2] and [int(x['n']) for x in group]==counts and all(int(x['k'])==selected_k for x in group)
        return [100*int(x['hits'])/int(x['n']) for x in group]
    files = [args.direct / model / attr / f'{s}.json' for s in SEEDS]
    if not all(f.is_file() for f in files):
        return []
    root = args.pairs / 'industry_ext' if attr == 'industry' else args.pairs
    groups = json.loads((root / 'read5' / 'pairs' / f'{model}.json').read_text())[attr]
    if len(groups) != 3:
        raise ValueError(f'Expected three matched draws for {model}/{attr}')
    scores = []
    for s, path in enumerate(files):
        z = json.loads(path.read_text())
        spec = dict(model=model, attribute=attr, seed=s, layer=MODELS[model],
                    k=selected_k, operation='replace', ended=True)
        if any(z.get(k) != v for k, v in spec.items()):
            raise ValueError(f'Invalid direct replacement protocol in {path}')
        rows, pairs = z['rows'], groups[s]
        if len(rows) != counts[s] or len(pairs) != counts[s]:
            raise ValueError(f'Pair count mismatch in {path}')
        hits = 0
        for i, (row, pair) in enumerate(zip(rows, pairs)):
            if (not pair['target'] or pair['question'] != attr
                    or pair['base_answer'] == pair['written_value']
                    or any(row[k] != v for k, v in pair.items())):
                raise ValueError(f'Pair mismatch in {path} at row {i}')
            if not row['pred_candidate']:
                raise ValueError(f'Missing prediction in {path} at row {i}')
            hits += row['pred_candidate'] == pair['written_value']
        scores.append(100 * hits / counts[s])
    return scores


def emit(filename, header, rows):
    body = '\n'.join(' & '.join(row) + r'\\' for row in rows)
    (ROOT / filename).write_text(header + '\n' + body + '\n' +
                                r'\bottomrule\end{tabular*}\end{table*}' + '\n')



def reading_inputs():
    """Validate all three draws and verify the archived fixed-width scores."""
    expected = {(m,a,s) for m in MODELS for a in ATTRS for s in SEEDS}
    if (ROOT / 'reading20.csv').is_file():
        fixed = read_csv('reading20.csv')
    else:
        with zipfile.ZipFile(ROOT / 'before-direct-only.zip') as z:
            fixed = list(csv.DictReader(z.read('reading20.csv').decode().splitlines()))
    def keyed(rows):
        records = {(r['model'],r['attribute'],int(r['seed'])): r for r in rows}
        if len(rows) != len(expected) or set(records) != expected:
            raise ValueError('Each model and attribute requires exactly seeds 0, 1 and 2.')
        return records
    widths, old = keyed(read_csv('sca_k.csv')), keyed(fixed)
    selected = {}
    for key, row in widths.items():
        m,a,s = key
        k = int(row['k_selected'])
        if not 20 <= k <= 100 or selected.setdefault((m,a), k) != k:
            raise ValueError(f'Inconsistent reference-selected width for {m}/{a}')
        if not math.isclose(float(row['reading20']), float(old[key]['ours20'])):
            raise ValueError(f'Unexpected fixed-width reading score for {key}')
        if not 0 <= float(row['reading_selected']) <= 100:
            raise ValueError(f'Invalid reading score for {key}')
    return widths, selected


def reading_tables(widths):
    """Use archived baseline summaries and reaggregate SCA from per-seed rates."""
    archived = (ROOT / 'read_matched_sd.tex').read_text().splitlines()
    rows = [line.rstrip('\\').split(' & ')[1:] for line in archived if ' & ' in line]
    labels = {**ATTRS, 'mean':r'\textbf{Mean (7)}'}
    if len(rows) != len(MODELS)*len(labels):
        raise ValueError('Unexpected baseline table length')
    main_rows = {a:[(r'\rowcolor{sandlight}' if i%2==0 else '') + name]
                 for i,(a,name) in enumerate(labels.items())}
    details = []
    def parse(cell):
        if cell == r'\waitcell':
            return None
        score, spread = re.findall(r'\d+\.\d+',cell)
        return score, spread
    for i,(m,label) in enumerate(zip(MODELS, ('Llama','Qwen','GLM'))):
        if i:
            details.append(r'\midrule')
        for j,(a,name) in enumerate(labels.items()):
            archived_name, *data = rows[i*len(labels)+j]
            if archived_name != name or len(data) != 4:
                raise ValueError(f'Unexpected baseline label for {m}/{a}')
            subset = list(ATTRS) if a=='mean' else [a]
            def summary(column):
                per_seed = [mean(float(widths[m,b,s][column]) for b in subset) for s in SEEDS]
                return f'{mean(per_seed):.2f}', f'{stdev(per_seed):.2f}'
            if summary('reading20') != parse(data[3]):
                raise ValueError(f'Archived SCA summary mismatch for {m}/{a}')
            cells = [parse(x) for x in data[:3]] + [summary('reading_selected')]
            best = max(float(c[0]) for c in cells if c is not None)
            head = r'\multirow{8}{*}{\textbf{'+label+'}}' if j==0 else ''
            sd_row = [head, name]
            for c in cells:
                if c is None:
                    main_rows[a].append(r'\waitcell')
                    sd_row.append(r'\waitcell')
                else:
                    score, spread = c
                    win = float(score) == best
                    main_rows[a].append(r'\textbf{'+score+'}' if win else score)
                    value = r'\mathbf{'+score+'}' if win else score
                    sd_row.append('$'+value+r'_{\pm '+spread+'}$')
            details.append(' & '.join(sd_row)+r'\\')
    main_lines = [' & '.join(row) + r'\\' for row in main_rows.values()]
    main_lines.insert(-1,r'\midrule')
    (ROOT / 'read_selected.tex').write_text('\n'.join(main_lines)+'\n')
    (ROOT / 'read_selected_sd.tex').write_text('\n'.join(details)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--direct', type=Path)
    parser.add_argument('--pairs', type=Path)
    args = parser.parse_args()
    if (args.direct is None) != (args.pairs is None):
        parser.error('Provide both --direct and --pairs.')
    baselines = {}
    for row in read_csv('direct_data/baselines.csv'):
        if row['method'] not in METHODS[:2]:
            continue
        key = row['model'], row['attribute'], row['method'], int(row['seed'])
        if key in baselines:
            raise ValueError(f'Duplicate baseline result {key}')
        baselines[key] = row
    widths, selected = reading_inputs()
    reading_tables(widths)
    table, dispersion, k_table = [], [], []
    for a, name in ATTRS.items():
        row = [name]
        k_row = [name]
        for m in MODELS:
            counts = []
            for s in SEEDS:
                n, = {int(baselines[m,a,t,s]['n']) for t in METHODS[:2]}
                counts.append(n)
            scores = []
            for t in METHODS[:2]:
                trials = [baselines[m,a,t,s] for s in SEEDS]
                if not all(v['pct'] for v in trials):
                    scores.append([])
                    continue
                if any(not math.isclose(float(v['pct']), 100 * float(v['hits']) / int(v['n']))
                       for v in trials):
                    raise ValueError(f'Invalid rate for {m}/{a}/{t}')
                scores.append([float(v['pct']) for v in trials])
            scores.append(direct_scores(args, m, a, counts, selected[m,a]))
            rates = [mean(x) if x else None for x in scores]
            available = [x for x in rates if x is not None]
            for rate in rates:
                if rate is None:
                    row.append(r'\waitcell')
                elif len(available) > 1 and rate == max(available):
                    row.append(r'\textbf{%.2f}' % rate)
                else:
                    row.append(f'{rate:.2f}')
            dispersion.append([m, name, *map(str,counts),
                               *(r'$%.2f_{\pm %.2f}$' % (mean(x), stdev(x))
                                 if x else r'\waitcell' for x in scores)])
            k_row.append(str(selected[m,a]))
        table.append(row)
        k_table.append(k_row)
    sd = []
    for m,label in zip(MODELS, ('Llama','Qwen','GLM')):
        for item in dispersion:
            if item[0] == m:
                sd.append([r'\midrule ' + label if item[1]=='Birth country' else '', *item[1:]])
    emit('direct_table.tex',r"""\begin{table*}[t]
\centering
\caption{\textbf{Target recovery on matched writing trials.} Hit rates (\%) average three draws. SCA uses the same $k^*$ as in reading. Bold marks the highest rate where at least two methods have results. TBD denotes unfinished runs. Appendix Table~\ref{tab:writing-sd} gives counts and standard deviations.}
\label{tab:writing}
\small\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.12}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l*{3}{rrr}@{}}
\toprule
&\multicolumn{3}{c}{\textbf{Llama}}&\multicolumn{3}{c}{\textbf{Qwen}}&\multicolumn{3}{c}{\textbf{GLM}}\\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}
\rowcolor{sand}Attribute & RAVEL & LRE & Ours & RAVEL & LRE & Ours & RAVEL & LRE & Ours\\
\midrule""",table)
    emit('direct_sd.tex',r"""\begin{table*}[t]
\centering
\caption{\textbf{Writing trials and variation across draws.} SCA replaces $k^*$ coordinates at the final name token (Table~\ref{tab:sca-k}). Counts include repeated pairs for the target question. Rates are means with sample standard deviations across three draws. LRE averages three fits within each draw before computing variation. TBD denotes unfinished runs.}
\label{tab:writing-sd}
\small\setlength{\tabcolsep}{2pt}\renewcommand{\arraystretch}{1.13}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrr*{3}{r}@{}}
\toprule
&&\multicolumn{3}{c}{Pairs by seed}&\multicolumn{3}{c}{Target recovery (\%)}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}
\rowcolor{sand}Model & Attribute & 0 & 1 & 2 & RAVEL & LRE & Ours\\""",sd)

    emit('direct_k.tex', r"""\begin{table*}[t]
\centering
\caption{\textbf{Selected dimensions for reading and writing.} Each entry gives the width $k^*$ selected on the model's reference names.}
\label{tab:sca-k}
\small
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrr@{}}
\toprule
\rowcolor{sand}Attribute & Llama & Qwen & GLM\\
\midrule""", k_table)
if __name__ == '__main__':
    main()
