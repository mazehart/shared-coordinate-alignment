from sca.layout import artifact, DATA_ROOT, RUNS, PROJECT, WIDTHS, single_gpu_visible
import csv,statistics as st
from collections import Counter
from sca.experiments.reading_data import HERE,MODELS,SIX,widths

def main():
    records={}; w=widths()
    for m in MODELS:
        with (HERE/f'position_{m}.csv').open() as f:rows=list(csv.DictReader(f))
        assert len(rows)==600
        for r in rows:
            a=r['attribute'];i=int(r['person_idx']);f,e=r['first'],r['end'];key=m,a,i
            assert a in SIX and int(r['k'])==w[m,a][0] and r['seed']=='0' and key not in records and f and e and int(r['same'])==int(f==e)
            records[key]=int(f==e)
    assert set(records)=={(m,a,i) for m in MODELS for a in SIX for i in range(100)}
    with (HERE/'position_agreement_selected.csv').open('x',newline='') as f:
        out=csv.writer(f);out.writerow(['model','attribute','k','agreement_pct'])
        for m in MODELS:
            counts=[sum(records[m,a,i] for a in SIX) for i in range(100)]
            for a in SIX:out.writerow([m,a,w[m,a][0],sum(records[m,a,i] for i in range(100))])
            out.writerow([m,'MEAN','',st.mean(counts)*100/6]);out.writerow([m,'ALL_SIX','',counts.count(6)])
if __name__=='__main__':main()
