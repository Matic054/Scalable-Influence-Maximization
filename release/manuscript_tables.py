"""Regenerate manuscript comparison counts, influence gaps and horizon table.
Uses archived 10k-trial quality and separately measured local selection times.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean, median

MAIN = ('ALE_T3', 'IPL_T3_propc8_ordinary', 'DMP_T2_propc8_ordinary',
        'DMP_T5_propc8_ordinary', 'SKIM_l64_k64', 'IMM_e0.1', 'IRIE_MIOA')
HORIZONS = tuple(f'DMP_T{t}_propc8_ordinary' for t in range(1, 6))
LIGHT = ('weighted_degree', 'weighted_degree_discount', 'one_round_coverage',
         'random', 'OPIMC_vanilla_e0.1', 'SUBSIM_native_e0.1')


def read(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with Path(path).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def case(r):
    return r['graph_id'], int(r['K'])


def key(r):
    return (*case(r), r['method'])


def greater(a, b):
    return a-b > 1e-10*max(1, abs(a), abs(b))


def calculate(data, horizons, out):
    raw = read(data/'raw.csv'); timing = read(data/'local_timing_method_summary.csv')
    h = read(horizons)
    meta, reps = {}, defaultdict(list)
    for r in raw:
        c = case(r); info = (r['dataset'], r['model'], r['graph_kind'], int(r['n']), int(r['m']))
        if c in meta and meta[c] != info:
            raise ValueError('original graph metadata mismatch')
        meta[c] = info; reps[key(r)].append(r)
    real = {c for c, v in meta.items() if v[2] == 'real'}
    if len(meta) != 263 or len(real) != 51 or len(h) != 255:
        raise ValueError('unexpected publication grid')
    records = {}; timing_keys = set()
    for r in timing:
        k = key(r); c = k[:2]; ds, model, kind, n, m = meta[c]
        if k in timing_keys or r['dataset'] != ds or r['model'] != model or int(r['n']) not in ((0,n) if kind=='real' else (n,)):
            raise ValueError(f'timing metadata mismatch: {k}')
        timing_keys.add(k)
        rr = reps[k]
        if sorted(int(x['rep']) for x in rr) != [0,1,2]:
            raise ValueError(f'original repetition mismatch: {k}')
        good = [x for x in rr if x['status']=='complete' and x['mc_complete'].lower()=='true'
                and float(x['mc_trials'])==10000 and x['influence']!='']
        s = mean(float(x['influence']) for x in good) if len(good)==3 else None
        t = float(r['median_complete_seconds']) if int(r['complete'])==3 else None
        records[k] = (s,t)
    expected = {(*c,m) for c in meta for m in (*MAIN,*LIGHT)}
    if timing_keys != expected:
        raise ValueError('unexpected timing grid')
    seen = set(); max_diff = 0.
    for r in h:
        k = key(r); c = k[:2]; t = int(r['T'])
        if (k in seen or c not in real or t not in range(1,6) or k[2]!=HORIZONS[t-1]
            or (r['dataset'],r['model'])!=meta[c][:2] or int(r['trials'])!=10000
            or r['complete_protocol'].lower()!='true'):
            raise ValueError(f'invalid horizon record: {k}')
        seen.add(k); s=float(r['influence'])
        if k[2] in MAIN:
            orig=records[k][0]
            if orig is None or abs(orig-s)>1e-5:
                raise ValueError(f'horizon disagrees with original spread: {k}')
            max_diff=max(max_diff,abs(orig-s))
        else:
            records[k]=(s,float(r['selection_seconds']))
    if seen != {(*c,m) for c in real for m in HORIZONS}:
        raise ValueError('incomplete horizon grid')
    def compare(a,b):
        rows=[]
        for c in meta:
            x,y=records.get((*c,a),(None,None)),records.get((*c,b),(None,None))
            if None in (*x,*y): continue
            s,t=x; q,u=y
            rows.append((greater(s,q),t<u,u/t))
        return dict(method=a,competitor=b,cases=len(rows),higher_spread=sum(x[0] for x in rows),
            faster=sum(x[1] for x in rows),both=sum(x[0] and x[1] for x in rows),
            median_speedup=median(x[2] for x in rows))
    comparisons=[compare('ALE_T3',b) for b in LIGHT]
    comparisons += [compare('IPL_T3_propc8_ordinary',b) for b in ('SKIM_l64_k64','IRIE_MIOA','IMM_e0.1')]
    comparisons += [compare('DMP_T5_propc8_ordinary','IMM_e0.1')]
    # Unlike the original seven-method reference, include extra horizons wherever
    # evaluated, as in the manuscript discussion table. Exclude capped IMM.
    pool=tuple(dict.fromkeys((*MAIN,*HORIZONS)))
    refs={c:max(records[(*c,m)][0] for m in pool if (*c,m) in records and records[(*c,m)][0] is not None) for c in meta}
    def gaps(method, subset):
        return [100*(1-records[(*c,method)][0]/refs[c]) for c in subset]
    horizon_rows=[]
    for t,m in enumerate(HORIZONS,1):
        g=gaps(m,real)
        speed=[records[(*c,m)][1]/records[(*c,'IPL_T3_propc8_ordinary')][1] for c in real]
        horizon_rows.append(dict(T=t,cases=len(g),median_gap_pct=median(g),mean_gap_pct=mean(g),median_time_vs_IPL=median(speed)))
    pareto,available=Counter(),Counter()
    for c in meta:
        rows=[(k[2],*v) for k,v in records.items() if k[:2]==c and None not in v]
        for m,s,t in rows:
            available[m]+=1
            pareto[m]+=not any(q!=m and u<=t and not greater(s,v) and (u<t or greater(v,s)) for q,v,u in rows)
    pareto_rows=[dict(method=m,available=available[m],pareto=pareto[m]) for m in sorted(available)]
    ipl=gaps('IPL_T3_propc8_ordinary',meta)
    dmp=gaps('DMP_T5_propc8_ordinary',meta)
    dmp_no_ws=gaps('DMP_T5_propc8_ordinary',[c for c,v in meta.items() if v[0]!='WS'])
    report=dict(cases=len(meta),real_cases=len(real),horizon_rows=len(h),max_horizon_original_spread_difference=max_diff,
                ipl_median_gap_pct=median(ipl),ipl_mean_gap_pct=mean(ipl),dmp5_mean_gap_pct=mean(dmp),
                dmp5_mean_gap_excluding_ws_pct=mean(dmp_no_ws),
                note='T1/T3/T4 times are single local selections; T2/T5 and original methods use local three-repetition medians. Best reference includes all available accurate methods, including extra horizons.')
    out.mkdir(parents=True,exist_ok=True)
    write(out/'manuscript_pairwise_comparisons.csv',comparisons)
    write(out/'manuscript_horizon_tradeoff.csv',horizon_rows)
    write(out/'manuscript_pareto.csv',pareto_rows)
    (out/'manuscript_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True,help='Staged analysis directory')
    p.add_argument('--horizons',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); calculate(a.data,a.horizons,a.out)


if __name__=='__main__': main()
