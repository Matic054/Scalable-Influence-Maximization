#!/usr/bin/env python3
"""Read-only, reproducible analysis for higher-accuracy IM methods.

Inputs:
  original consolidated analysis/raw.csv from summarize.py (10k IC MC per case),
  263-case final *same-machine* local_timing_method_summary.csv,
  completed 51-case horizon_results.csv (T=1,...,5; 10k *paired* MC),
  optional original paired_method_comparisons.csv.

No selection, IC simulations, dataset preparation, or source modifications.
Run from the frozen paper_benchmark checkout, or with any Python having matplotlib.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

MAIN = ('ALE_T3','IPL_T3_propc8_ordinary','DMP_T2_propc8_ordinary',
        'DMP_T5_propc8_ordinary','SKIM_l64_k64','IMM_e0.1','IRIE_MIOA')
NEW = ('DMP_T1_propc8_ordinary','DMP_T3_propc8_ordinary','DMP_T4_propc8_ordinary')
ALL = ('ALE_T3','IPL_T3_propc8_ordinary',*(f'DMP_T{i}_propc8_ordinary' for i in range(1,6)),
       'SKIM_l64_k64','IMM_e0.1','IRIE_MIOA')
SKIM = 'SKIM_l64_k64'
CAP_STATUSES = ('rr_member_cap', 'rr_set_cap')
CAPPED_DISPLAY = 'IMM (RR-capped; uncertified)'
DISPLAYS = {'ALE_T3':'ALE T=3','IPL_T3_propc8_ordinary':'IPL T=3',
            **{f'DMP_T{i}_propc8_ordinary':f'DMP T={i}' for i in range(1,6)},
            'SKIM_l64_k64':'SKIM','IMM_e0.1':'IMM eps=0.1','IRIE_MIOA':'IRIE'}
DMP = tuple(f'DMP_T{i}_propc8_ordinary' for i in range(1,6))
SYNTH = ('ER','BA','SBM','WS')
LARGE = ('Pokec','WikiTalk','YouTube')
PLOT_CORE = ('ALE_T3','IPL_T3_propc8_ordinary','DMP_T2_propc8_ordinary',
             'DMP_T5_propc8_ordinary',SKIM,'IMM_e0.1','IRIE_MIOA')
PLOT_LARGE = ('ALE_T3','IPL_T3_propc8_ordinary',
              'DMP_T1_propc8_ordinary','DMP_T3_propc8_ordinary','DMP_T5_propc8_ordinary',
              SKIM,'IMM_e0.1','IRIE_MIOA')


def readcsv(path):
    with Path(path).open(newline='',encoding='utf8') as f:return list(csv.DictReader(f))


def save(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    if not fields: raise ValueError('Cannot determine CSV columns: '+str(path))
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def val(v):
    try:
        if v is None or str(v).strip()=='' or str(v).lower() in ('nan','none'):return None
        x=float(v)
        return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None


def med(v):
    a=[x for x in v if x is not None]
    return statistics.median(a) if a else None


def avg(v):
    a=[x for x in v if x is not None]
    return statistics.fmean(a) if a else None


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def slug(s):return ''.join(ch if ch.isalnum() or ch in ('-','_') else '_' for ch in str(s))


def near_gt(a,b):
    if a is None or b is None:return False
    return a-b > 1e-10*max(1,abs(a),abs(b))


def prepare(raw_path,timing_path,horizon_path):
    raw=readcsv(raw_path);timing=readcsv(timing_path);horizon=readcsv(horizon_path)
    if not raw or not timing or not horizon:raise ValueError('An input CSV is empty')
    for name,data,fields in [
       ('raw',raw,('graph_id','dataset','graph_kind','model','K','method','rep','n','m','influence','status','mc_trials','mc_complete')),
       ('timing',timing,('graph_id','K','method','dataset','model','complete','median_complete_seconds','status_counts')),
       ('horizon',horizon,('graph_id','dataset','model','K','T','method','influence','influence_se','trials','complete_protocol','paired_se_vs_T5','selection_seconds','seed_set_sha256'))]:
        missing=set(fields)-set(data[0]);
        if missing:raise ValueError(name+' lacks columns '+str(sorted(missing)))
    cases_raw={(r['graph_id'],int(r['K'])) for r in raw}
    cases_t={(r['graph_id'],int(r['K'])) for r in timing}
    if cases_raw!=cases_t or len(cases_raw)!=263:
        raise ValueError('Expected same 263 (graph_id,K) cases: MC='+str(len(cases_raw))+' local='+str(len(cases_t)))
    meta={};reps=defaultdict(list)
    for r in raw:
        k=(r['graph_id'],int(r['K']));m=(r['dataset'],r['model'],r['graph_kind'],int(r['n']),int(r['m']))
        if k in meta and meta[k]!=m:raise ValueError('Inconsistent original metadata: '+str(k))
        meta[k]=m
        key=k+(r['method'],)
        reps[key].append(r)
    tm={}
    for r in timing:
        key=(r['graph_id'],int(r['K']),r['method'])
        if key in tm:raise ValueError('Duplicate timing key '+str(key))
        tm[key]=r
    horizon_map={};horizon_cases=set()
    for r in horizon:
        k=(r['graph_id'],int(r['K']));method=r['method'];
        if k not in meta or meta[k][2]!='real':raise ValueError('Horizon on non-matching or non-real case '+str(k))
        if (r['dataset'],r['model'])!=meta[k][:2]:raise ValueError('Horizon metadata mismatch '+str(k))
        if int(r['T']) not in range(1,6) or method!=f"DMP_T{int(r['T'])}_propc8_ordinary":
            raise ValueError('Unexpected DMP horizon method '+method)
        if int(r['trials'])!=10000 or str(r['complete_protocol']).lower()!='true':
            raise ValueError('Horizon incomplete '+str(k))
        key=k+(method,)
        if key in horizon_map:raise ValueError('Duplicate horizon row '+str(key))
        horizon_map[key]=r;horizon_cases.add(k)
    if len(horizon_cases)!=51 or len(horizon_map)!=255 or {k[0] for k in horizon_cases}!={k[0] for k,m in meta.items() if m[2]=='real'}:
        raise ValueError('Expected exactly 51 real graph/K cases and 255 horizon measurements')
    records={};quality_reps={}
    for k,info in meta.items():
        for method in MAIN:
            key=k+(method,)
            t=tm.get(key)
            if t is None:raise ValueError('Missing timing row '+str(key))
            if (t['dataset'],t['model'])!=info[:2] or (int(t['n'])>0 and int(t['n'])!=info[3]):
                raise ValueError('Timing metadata mismatch '+str(key))
            sel=reps.get(key,[])
            if len(sel)!=3 or sorted(int(x['rep']) for x in sel)!=[0,1,2]:
                raise ValueError('Expected 3 original seed selections '+str(key))
            good=[x for x in sel if x['status']=='complete' and str(x['mc_complete']).lower()=='true'
                  and int(float(x['mc_trials']))==10000 and val(x['influence']) is not None]
            ncomplete=int(t['complete']);
            if ncomplete<0 or ncomplete>3:raise ValueError('Invalid timing complete count '+str(key))
            spread=avg([float(x['influence']) for x in good]) if len(good)==3 else None
            runtime=val(t['median_complete_seconds']) if ncomplete==3 else None
            # IMM may return a K-seed solution at an RR-member/set resource cap.
            # These returned sets WERE evaluated by 10,000 MC trials, but no
            # (1-1/e-epsilon) performance certificate was obtained. Keep the
            # empirical quality/time pair in dedicated fields and NEVER count
            # it as a complete IMM run in winner counts, Pareto tables, etc.
            capped = []
            cap_status = None
            capped_runtime = None
            if method == 'IMM_e0.1':
                capped = [x for x in sel if x['status'] in CAP_STATUSES and
                          str(x['mc_complete']).lower() == 'true' and
                          int(float(x['mc_trials'])) == 10000 and val(x['influence']) is not None]
                raw_status = Counter(x['status'] for x in sel)
                local_status = json.loads(t['status_counts'])
                if len(sel) == 3 and len(set(x['status'] for x in sel)) == 1 and sel[0]['status'] in CAP_STATUSES:
                    cap_status = sel[0]['status']
                    if raw_status != Counter({cap_status: 3}) or local_status != {cap_status: 3} or ncomplete != 0:
                        raise ValueError('IMM cap status/provenance disagreement: '+str(key))
                    capped_runtime = val(t.get('median_capped_seconds'))
                    if capped_runtime is None:
                        raise ValueError('Missing capped IMM local selection time: '+str(key))
                elif capped or ncomplete != 3:
                    raise ValueError('Unexpected IMM mixed cap statuses: '+str(key))
            quality_reps[key]=[(int(x['rep']),float(x['influence'])) for x in good]
            records[key]=dict(graph_id=k[0],K=k[1],dataset=info[0],model=info[1],graph_kind=info[2],
                n=info[3],m=info[4],method=method,display=DISPLAYS[method],influence=spread,
                runtime_seconds=runtime,influence_source='original_10000_MC' if spread is not None else 'not_complete',
                runtime_source='same_PC_3_repetition_median' if runtime is not None else 'not_complete',
                influence_mc_se=avg([val(x['influence_se']) for x in good]) if len(good)==3 else None,
                selection_spread_sd=statistics.stdev([float(x['influence']) for x in good]) if len(good)==3 else None,
                original_quality_complete_reps=len(good),original_statuses=json.dumps(dict(Counter(x['status'] for x in sel)),sort_keys=True),
                local_timing_complete_reps=ncomplete,local_timing_statuses=t['status_counts'],
                local_timing_capped_seconds=val(t.get('median_capped_seconds')),
                quality_time_comparable=spread is not None and runtime is not None,
                capped_imm_influence=avg([float(x['influence']) for x in capped]) if len(capped)==3 else None,
                capped_imm_runtime_seconds=capped_runtime,
                capped_imm_status=cap_status,
                capped_imm_quality_repetitions=len(capped),
                capped_imm_runtime_repetitions=3 if capped_runtime is not None else 0,
                capped_imm_mc_se=avg([val(x.get('influence_se')) for x in capped]) if len(capped)==3 else None,
                capped_imm_quality_time_available=len(capped)==3 and capped_runtime is not None)
    # Real-network T2/T5 must agree exactly across the independent MC files.
    for key,h in horizon_map.items():
        if key[2] in MAIN:
            orig=records[key]['influence']
            if orig is None or abs(orig-float(h['influence']))>1e-5:
                raise ValueError('Horizon and original MC disagree: '+str(key))
        else:
            records[key]=dict(graph_id=key[0],K=key[1],dataset=meta[key[:2]][0],
                model=meta[key[:2]][1],graph_kind='real',n=meta[key[:2]][3],m=meta[key[:2]][4],
                method=key[2],display=DISPLAYS[key[2]],influence=float(h['influence']),
                runtime_seconds=float(h['selection_seconds']),influence_source='horizon_10000_MC',
                runtime_source='one_local_horizon_selection',influence_mc_se=val(h['influence_se']),
                selection_spread_sd=None,original_quality_complete_reps=1,
                original_statuses='{"complete": 1}',local_timing_complete_reps=1,
                local_timing_statuses='{"complete": 1}',local_timing_capped_seconds=None,
                quality_time_comparable=True)
    if len(records)!=263*len(MAIN)+51*len(NEW):raise AssertionError('Unexpected joined data size')
    for k in meta:
        base=records[k+(SKIM,)]
        for method in ALL:
            row=records.get(k+(method,))
            if not row:continue
            row['spread_pct_skim']=100*row['influence']/base['influence'] if row['influence'] is not None and base['influence'] and base['influence']>0 else None
            row['runtime_div_skim']=row['runtime_seconds']/base['runtime_seconds'] if row['runtime_seconds'] is not None and base['runtime_seconds'] and base['runtime_seconds']>0 else None
            if method == 'IMM_e0.1':
                row['capped_imm_spread_pct_skim']=(100*row['capped_imm_influence']/base['influence']
                    if row['capped_imm_quality_time_available'] and base['influence'] and base['influence']>0 else None)
                row['capped_imm_runtime_div_skim']=(row['capped_imm_runtime_seconds']/base['runtime_seconds']
                    if row['capped_imm_quality_time_available'] and base['runtime_seconds'] and base['runtime_seconds']>0 else None)
        eligible=[r for (gid,K,m),r in records.items() if (gid,K)==k and m in MAIN and r['influence'] is not None]
        ref=max(r['influence'] for r in eligible) if eligible else None
        for method in ALL:
            row=records.get(k+(method,))
            if row:row['spread_pct_best_original_main']=100*row['influence']/ref if ref and row['influence'] is not None else None
    return records,meta,horizon_map,quality_reps


def group_label(r):
    return [("ALL",), (r['graph_kind'],), (r['dataset'],r['model'])]


def pairwise_vs_skim(records,meta):
    details=[];groups=defaultdict(list)
    for k in sorted(meta):
        b=records[k+(SKIM,)]
        for method in ALL:
            if method==SKIM or k+(method,) not in records:continue
            r=records[k+(method,)]
            matched=(r['quality_time_comparable'] and b['quality_time_comparable'])
            q=r['influence']-b['influence'] if matched else None
            out=dict(graph_id=k[0],K=k[1],dataset=r['dataset'],model=r['model'],graph_kind=r['graph_kind'],
                method=method,display=r['display'],comparable=matched,
                spread=r['influence'],skim_spread=b['influence'],spread_diff=q,
                spread_pct_skim=r['spread_pct_skim'],selection_time_s=r['runtime_seconds'],
                skim_selection_time_s=b['runtime_seconds'],runtime_div_skim=r['runtime_div_skim'],
                higher_spread=near_gt(r['influence'],b['influence']) if matched else None,
                faster=r['runtime_seconds']<b['runtime_seconds'] if matched else None,
                dominates=(near_gt(r['influence'],b['influence']) and r['runtime_seconds']<b['runtime_seconds']) if matched else None,
                runtime_source=r['runtime_source'])
            details.append(out)
            for group in group_label(r):groups[(group,method)].append(out)
    summary=[]
    for (group,m),v in sorted(groups.items()):
        matched=[r for r in v if r['comparable']]
        summary.append(dict(group='|'.join(group),method=m,display=DISPLAYS[m],
            available_cases=len(v),matched_cases=len(matched),missing_or_failed=len(v)-len(matched),
            higher_influence=sum(r['higher_spread'] for r in matched),
            lower_influence=sum(near_gt(r['skim_spread'],r['spread']) for r in matched),
            estimated_influence_ties=sum(not near_gt(r['skim_spread'],r['spread']) and not near_gt(r['spread'],r['skim_spread']) for r in matched),
            faster=sum(r['faster'] for r in matched),both=sum(r['dominates'] for r in matched),
            median_spread_pct_skim=med([r['spread_pct_skim'] for r in matched]),
            median_runtime_div_skim=med([r['runtime_div_skim'] for r in matched])))
    return details,summary


def groups_table(records):
    outputs={}
    scopes=('synthetic_family_model','synthetic_n_K','real_model','real_K','all')
    for scope in scopes:
        groups=defaultdict(list)
        for r in records.values():
            if scope.startswith('synthetic') and r['graph_kind']!='synthetic':continue
            if scope.startswith('real') and r['graph_kind']!='real':continue
            if scope=='synthetic_family_model':group=(r['dataset'],r['model'])
            elif scope=='synthetic_n_K':group=(r['dataset'],r['model'],r['n'],r['K'])
            elif scope=='real_model':group=(r['dataset'],r['model'])
            elif scope=='real_K':group=(r['dataset'],r['model'],r['K'])
            else:group=('ALL',)
            groups[(group,r['method'])].append(r)
        tab=[]
        for (group,m),rr in sorted(groups.items()):
            good=[r for r in rr if r['quality_time_comparable']]
            tab.append(dict(group='|'.join(map(str,group)),method=m,display=DISPLAYS[m],
                n_cases=len(rr),n_quality_time_complete=len(good),
                mean_spread=avg([r['influence'] for r in good]),median_spread=med([r['influence'] for r in good]),
                median_spread_pct_skim=med([r['spread_pct_skim'] for r in good]),
                median_runtime_s=med([r['runtime_seconds'] for r in good]),
                median_runtime_div_skim=med([r['runtime_div_skim'] for r in good]),
                n_distinct_graph_ids=len({r['graph_id'] for r in rr}),
                n_single_run_timing=sum(r['runtime_source']=='one_local_horizon_selection' for r in good)))
        outputs[scope]=tab
    return outputs


def horizon_tables(records,hmap):
    rows=[]
    for key,h in sorted(hmap.items()):
        r=records[key]
        sk=records[key[:2]+(SKIM,)]
        t5=records[key[:2]+(DMP[-1],)]
        diff=float(h['influence'])-t5['influence']
        if abs(diff)<1e-9:diff=0.0
        se=val(h['paired_se_vs_T5'])
        rows.append(dict(dataset=r['dataset'],model=r['model'],graph_id=r['graph_id'],K=r['K'],
            T=int(h['T']),method=r['method'],n=r['n'],m=r['m'],influence=r['influence'],
            influence_se=r['influence_mc_se'],spread_pct_skim=r['spread_pct_skim'],
            delta_vs_T5=diff,delta_vs_T5_pct=100*diff/t5['influence'],paired_mc_se_vs_T5=se,
            ci95_delta_low=diff-1.96*se if se is not None else None,
            ci95_delta_high=diff+1.96*se if se is not None else None,
            selection_time_s=r['runtime_seconds'],relative_runtime_vs_T5=r['runtime_seconds']/t5['runtime_seconds'],
            timing_reps=1 if r['method'] in NEW else 3,
            seed_set_sha256=h['seed_set_sha256'],mc_trials=int(h['trials'])))
    return rows


def pareto(records,meta):
    allrows=[];counts=Counter();denom=Counter()
    for k in sorted(meta):
        rr=[r for key,r in records.items() if key[:2]==k and r['quality_time_comparable']]
        for r in rr:
            dominated_by=[q['method'] for q in rr if q['method']!=r['method'] and
                          q['runtime_seconds']<=r['runtime_seconds'] and not near_gt(r['influence'],q['influence']) and
                          (q['runtime_seconds']<r['runtime_seconds'] or near_gt(q['influence'],r['influence']))]
            fron=len(dominated_by)==0
            allrows.append(dict(graph_id=k[0],K=k[1],dataset=r['dataset'],model=r['model'],graph_kind=r['graph_kind'],
                method=r['method'],influence=r['influence'],runtime_seconds=r['runtime_seconds'],on_pareto=fron,
                dominated_by=';'.join(dominated_by),runtime_source=r['runtime_source']))
            for group in group_label(r):
                denom[(group,r['method'])]+=1
                if fron:counts[(group,r['method'])]+=1
    summary=[dict(group='|'.join(group),method=m,available_cases=num,
                  pareto_cases=counts[(group,m)],note='Descriptive; original 3-rep and new 1-run DMP timings differ')
             for (group,m),num in sorted(denom.items())]
    return allrows,summary


def original_paired(path,records):
    if path is None:return []
    rows=readcsv(path)
    if not rows:raise ValueError('Empty paired file: '+str(path))
    need=('graph_id','K','method_a','method_b','influence_difference_a_minus_b','paired_mc_standard_error')
    if set(need)-set(rows[0]):raise ValueError('Original paired CSV lacks '+str(set(need)-set(rows[0])))
    out=[]
    for row in rows:
        a,b=row['method_a'],row['method_b']
        if SKIM not in (a,b) or a==b:continue
        m=b if a==SKIM else a
        if m not in MAIN:continue
        k=(row['graph_id'],int(row['K']))
        if k+(m,) not in records or not records[k+(m,)]['quality_time_comparable']:continue
        diff=val(row['influence_difference_a_minus_b']);se=val(row['paired_mc_standard_error'])
        if diff is None or se is None:continue
        if a==SKIM:diff=-diff
        out.append(dict(graph_id=k[0],K=k[1],method=m,display=DISPLAYS[m],
                        method_minus_skim=diff,paired_mc_se=se,
                        ci95_low=diff-1.96*se,ci95_high=diff+1.96*se,
                        positive_at_nominal_95pct=diff-1.96*se>0,
                        negative_at_nominal_95pct=diff+1.96*se<0,
                        interpretation='Conditional on selected seed sets; excludes stochastic selection uncertainty'))
    return out


def latex_escape(s):return str(s).replace('&',r'\&').replace('_',r'\_').replace('%',r'\%')


def format_tex(path,summary,group):
    by={(r['group'],r['method']):r for r in summary}
    lines=[r'% Requires \usepackage{booktabs}',r'\begin{tabular}{lrrrrr}',r'\toprule',
           r'Method & Matched & Better spread & Faster & Both & Median spread / SKIM (\%) \\',r'\midrule']
    for m in ALL:
        if m==SKIM:continue
        r=by.get((group,m))
        if r is None:continue
        lines.append(f'{latex_escape(DISPLAYS[m])} & {r["matched_cases"]}/{r["available_cases"]} & {r["higher_influence"]} & {r["faster"]} & {r["both"]} & {r["median_spread_pct_skim"]:.2f} '+r'\\')
    lines += [r'\bottomrule',r'\end{tabular}']
    path.write_text('\n'.join(lines)+'\n',encoding='utf8')


def plt_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.titlesize':10,'axes.labelsize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,
        'axes.spines.right':False,'savefig.bbox':'tight'})
    return plt


def colors_for(plt):
    c=plt.rcParams['axes.prop_cycle'].by_key()['color']
    return {m:c[i%len(c)] for i,m in enumerate(ALL)}


def export_fig(fig,path,paper=True):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix('.png'),dpi=240 if paper else 145)
    if paper:
        fig.savefig(path.with_suffix('.pdf'))
        fig.savefig(path.with_suffix('.svg'))
    import matplotlib.pyplot as plt
    plt.close(fig)


def cap_field(ykey):
    return {'influence':'capped_imm_influence',
            'spread_pct_skim':'capped_imm_spread_pct_skim',
            'runtime_seconds':'capped_imm_runtime_seconds',
            'runtime_div_skim':'capped_imm_runtime_div_skim'}.get(ykey)


def plot_line(ax,items,m,col,xkey,ykey,ls='-'):
    vals=sorted([r for r in items if r['method']==m and r[ykey] is not None and r[xkey] is not None],key=lambda r:r[xkey])
    if vals:
        ax.plot([r[xkey] for r in vals],[r[ykey] for r in vals],marker='o',ms=3.1,lw=1.3,
                ls=ls,color=col[m],label=DISPLAYS[m])
    if m == 'IMM_e0.1' and cap_field(ykey):
        field=cap_field(ykey)
        caps=sorted([r for r in items if r['method']==m and r.get('capped_imm_quality_time_available')
                     and r.get(field) is not None and r[xkey] is not None],key=lambda r:r[xkey])
        if caps:
            ax.plot([r[xkey] for r in caps],[r[field] for r in caps],
                    marker='D',ms=3.7,mfc='white',mec=col[m],mew=1.25,
                    lw=1.2,ls=':',color=col[m],label=CAPPED_DISPLAY)


def common_legend(fig,axs,methods,columns=4):
    h,l=[],[]
    for ax in axs.flat:
        hh,ll=ax.get_legend_handles_labels()
        for a,b in zip(hh,ll):
            if b not in l:l.append(b);h.append(a)
    if h:fig.legend(h,l,ncol=min(columns,len(h)),loc='upper center',bbox_to_anchor=(.5,.955),frameon=False)


def plot_real_grid(records,methods,figdir,name):
    plt=plt_setup();col=colors_for(plt)
    for model in ('heterogeneous','wc'):
        fig,ax=plt.subplots(3,2,figsize=(11.4,9.5),squeeze=False)
        for i,dataset in enumerate(LARGE):
            subset=[r for r in records.values() if r['dataset']==dataset and r['model']==model]
            for j,(metric,title) in enumerate((('spread_pct_skim','Spread / SKIM (%)'),('runtime_seconds','Selection time (seconds)'))):
                a=ax[i,j]
                for m in methods:
                    plot_line(a,subset,m,col,'K',metric,ls='--' if m in ('ALE_T3',SKIM) else '-')
                if metric=='spread_pct_skim':a.axhline(100,ls=':',lw=.9,c='0.4')
                else:a.set_yscale('log')
                a.set_xscale('log');a.grid(alpha=.20)
                a.set_ylabel(dataset+'\n'+title if j==0 else title)
                ks=sorted({r['K'] for r in subset})
                # Avoid overlapping 1000/1135 labels at this compact panel size.
                if dataset=='YouTube' and model=='heterogeneous':ks=[k for k in ks if k!=1000]
                # Fixed data budgets only: Matplotlib's log minor ticks otherwise
                # insert overlapping 3×10¹, 4×10¹, ... labels for sparse WC panels.
                from matplotlib.ticker import NullLocator
                a.set_xticks(ks)
                a.xaxis.set_minor_locator(NullLocator())
                a.set_xticklabels([str(x) for x in ks],rotation=30,ha='right',fontsize=7)
                if i==2:a.set_xlabel('Seed budget K')
                if i==0:a.set_title('Influence quality (10,000 MC trials)' if j==0 else 'Selection-only runtime')
        common_legend(fig,ax,methods,columns=4)
        pretty='DMP horizon sensitivity' if name=='dmp_horizons' else 'Higher-accuracy IM methods'
        fig.suptitle(f'{pretty}: Pokec, WikiTalk, YouTube ({model})',y=.997,fontsize=12)
        if 'IMM_e0.1' in methods:
            fig.text(.5,.025,'Hollow diamonds = RR-capped IMM (empirically evaluated; no approximation certificate).',
                     ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.045 if 'IMM_e0.1' in methods else 0,1,.875))
        export_fig(fig,figdir/f'{name}_large_real_{model}_grid')


def plot_family_tradeoff(records,figdir):
    plt=plt_setup();col=colors_for(plt)
    for model in ('heterogeneous','wc'):
        fig,axs=plt.subplots(2,2,figsize=(11,7.7),squeeze=False)
        for ax,fam in zip(axs.flat,SYNTH):
            for m in PLOT_CORE:
                selected=[r for r in records.values() if r['graph_kind']=='synthetic' and r['dataset']==fam
                          and r['model']==model and r['method']==m and r['quality_time_comparable']]
                if selected:
                    x=med([r['runtime_div_skim'] for r in selected]);y=med([r['spread_pct_skim'] for r in selected])
                    ax.scatter(x,y,color=col[m],s=58,label=DISPLAYS[m],zorder=4)
                if m=='IMM_e0.1':
                    caps=[r for r in records.values() if r['graph_kind']=='synthetic' and r['dataset']==fam
                          and r['model']==model and r['method']==m and r.get('capped_imm_quality_time_available')]
                    if caps:
                        xc=med([r['capped_imm_runtime_div_skim'] for r in caps]);yc=med([r['capped_imm_spread_pct_skim'] for r in caps])
                        ax.scatter(xc,yc,facecolors='none',edgecolors=col[m],linewidths=1.5,
                                   marker='D',s=58,label=CAPPED_DISPLAY,zorder=4)
            ax.set(xscale='log',xlabel='Median selection runtime / SKIM',
                   ylabel='Median expected spread / SKIM (%)',title=f'{fam} ({model})')
            ax.axvline(1,c='0.5',lw=.8,ls=':');ax.axhline(100,c='0.5',lw=.8,ls=':');ax.grid(alpha=.18)
        common_legend(fig,axs,PLOT_CORE,columns=4)
        fig.suptitle('Higher-accuracy IM methods: casewise ratios, medians by synthetic family',y=.997,fontsize=11)
        fig.text(.5,.025,'Hollow diamonds = RR-capped, uncertified IMM; medians use available cases only.',ha='center',fontsize=8)
        fig.tight_layout(rect=(0,.05,1,.87))
        export_fig(fig,figdir/f'accurate_synthetic_family_tradeoff_{model}')


def plot_synthetic_scaling(records,figdir):
    plt=plt_setup();col=colors_for(plt)
    for metric,suffix,ylabel in [('runtime_seconds','runtime','Selection runtime (seconds)'),
                                 ('spread_pct_skim','quality','Expected spread / SKIM (%)')]:
        fig,axes=plt.subplots(2,2,figsize=(11,7.5),squeeze=False)
        for ax,fam in zip(axes.flat,SYNTH):
            for m in PLOT_CORE:
                grp=defaultdict(list)
                for r in records.values():
                    if r['dataset']==fam and r['model']=='heterogeneous' and r['K']==20 and r['method']==m and r['quality_time_comparable']:
                        grp[r['n']].append(r[metric])
                xs=sorted(grp)
                if xs:ax.plot(xs,[avg(grp[x]) for x in xs],marker='o',lw=1.25,ms=3,
                              color=col[m],label=DISPLAYS[m])
                if m=='IMM_e0.1':
                    caps=defaultdict(list)
                    ck=cap_field(metric)
                    for r in records.values():
                        if r['dataset']==fam and r['model']=='heterogeneous' and r['K']==20 and r['method']==m and r.get('capped_imm_quality_time_available'):
                            caps[r['n']].append(r[ck])
                    cx=sorted(caps)
                    if cx:
                        cy=[avg(caps[x]) for x in cx]
                        ax.plot(cx,cy,marker='D',mfc='white',mec=col[m],
                                lw=1.2,ls=':',ms=4,color=col[m],label=CAPPED_DISPLAY)
            ax.set_xscale('log');
            if suffix=='runtime':ax.set_yscale('log')
            else:ax.axhline(100,c='.45',ls=':',lw=.8)
            ax.set(xlabel='Vertices n (K=20 fixed)',ylabel=ylabel,title=fam);ax.grid(alpha=.18)
        common_legend(fig,axes,PLOT_CORE,columns=4)
        fig.suptitle(f'Synthetic size scaling, heterogeneous IC: {suffix}',y=.997,fontsize=11)
        fig.tight_layout(rect=(0,0,1,.88))
        export_fig(fig,figdir/f'accurate_synthetic_n_scaling_K20_{suffix}')


def plot_family_K(records,figdir):
    plt=plt_setup();col=colors_for(plt)
    for model in ('heterogeneous','wc'):
        for fam in SYNTH:
            # 100k graphs expose both moderate and large budgets, though they may come from distinct graph groups.
            use=[r for r in records.values() if r['dataset']==fam and r['n']==100000 and r['model']==model]
            if not use:continue
            fig,axs=plt.subplots(1,2,figsize=(10,4),squeeze=False)
            for j,(metric,ylabel) in enumerate((('spread_pct_skim','Spread / SKIM (%)'),('runtime_seconds','Selection time (s)'))):
                ax=axs[0,j]
                for m in PLOT_CORE:
                    grp=defaultdict(list)
                    for r in use:
                        if r['method']==m and r['quality_time_comparable']:grp[r['K']].append(r[metric])
                    xs=sorted(grp)
                    if xs:ax.plot(xs,[med(grp[x]) for x in xs],lw=1.2,marker='o',ms=3,
                                  color=col[m],label=DISPLAYS[m])
                    if m=='IMM_e0.1':
                        caps=defaultdict(list)
                        ck=cap_field(metric)
                        for r in use:
                            if r['method']==m and r.get('capped_imm_quality_time_available'):
                                caps[r['K']].append(r[ck])
                        cx=sorted(caps)
                        if cx:
                            cy=[med(caps[k]) for k in cx]
                            ax.plot(cx,cy,lw=1.2,ls=':',marker='D',
                                    mfc='white',mec=col[m],ms=4,color=col[m],label=CAPPED_DISPLAY)
                if metric=='runtime_seconds':ax.set_yscale('log')
                else:ax.axhline(100,c='.45',ls=':',lw=.8)
                ax.set(xlabel='Seed budget K',ylabel=ylabel);ax.grid(alpha=.18)
            handles,labels=axs[0,0].get_legend_handles_labels()
            if handles:fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
            fig.suptitle(f'{fam} n=100,000, {model}: seed-budget scaling',y=.998)
            fig.tight_layout(rect=(0,0,1,.83))
            export_fig(fig,figdir/f'accurate_synthetic_{fam}_{model}_n100000_K_tradeoff')


def plot_large_K500_pareto(records,figdir):
    plt=plt_setup();col=colors_for(plt)
    for model in ('heterogeneous','wc'):
        fig,axes=plt.subplots(1,3,figsize=(12.0,4.1),squeeze=False)
        for i,ds in enumerate(LARGE):
            ax=axes[0,i]
            for m in ALL:
                v=[r for r in records.values() if r['dataset']==ds and r['model']==model and r['K']==500 and r['method']==m and r['quality_time_comparable']]
                if not v:continue
                r=v[0];ax.scatter(r['runtime_seconds'],r['spread_pct_skim'],color=col[m],s=60,label=DISPLAYS[m])
            caps=[r for r in records.values() if r['dataset']==ds and r['model']==model
                  and r['K']==500 and r['method']=='IMM_e0.1' and r.get('capped_imm_quality_time_available')]
            if caps:
                r=caps[0]
                ax.scatter(r['capped_imm_runtime_seconds'],r['capped_imm_spread_pct_skim'],
                           edgecolors=col['IMM_e0.1'],facecolors='none',linewidths=1.5,
                           marker='D',s=70,label=CAPPED_DISPLAY)
            ax.set_xscale('log');ax.axhline(100,ls=':',lw=.8,c='.45');ax.grid(alpha=.17)
            ax.set(xlabel='Selection time (s)',ylabel='Spread / SKIM (%)' if i==0 else '',title=ds)
        common_legend(fig,axes,ALL,columns=5)
        fig.suptitle(f'Quality–runtime frontier at K=500 ({model})',y=.999,fontsize=11)
        fig.tight_layout(rect=(0,0,1,.82))
        export_fig(fig,figdir/f'accurate_large_real_K500_frontier_{model}')


def plot_exploratory(records,figdir):
    plt=plt_setup();col=colors_for(plt)
    cats=sorted({(r['dataset'],r['model'],r['n'] if r['graph_kind']=='synthetic' else None)
                 for r in records.values()})
    for ds,model,n in cats:
        subset=[r for r in records.values() if r['dataset']==ds and r['model']==model and (n is None or r['n']==n)]
        methods=ALL if n is None else PLOT_CORE
        for metric,suffix,ylabel in [('influence','absolute_spread','Expected activated vertices'),
                                     ('spread_pct_skim','relative_skim','Expected spread / SKIM (%)'),
                                     ('runtime_seconds','runtime','Selection time (s)')]:
            fig,ax=plt.subplots(figsize=(8.2,4.8))
            for m in methods:
                grp=defaultdict(list)
                for r in subset:
                    if r['method']==m and r['quality_time_comparable']:grp[r['K']].append(r[metric])
                xs=sorted(grp)
                if xs:ax.plot(xs,[avg(grp[k]) for k in xs],marker='o',ms=3,lw=1.1,
                              color=col[m],label=DISPLAYS[m])
                # The capped IMM results were empirically evaluated but uncertified.
                if m=='IMM_e0.1':
                    caps=defaultdict(list)
                    ck=cap_field(metric)
                    for r in subset:
                        if r['method']==m and r.get('capped_imm_quality_time_available'):
                            caps[r['K']].append(r[ck])
                    cx=sorted(caps)
                    if cx:
                        cy=[avg(caps[k]) for k in cx]
                        ax.plot(cx,cy,marker='D',mfc='white',mec=col[m],
                                ms=4,lw=1.1,ls=':',color=col[m],label=CAPPED_DISPLAY)
            if suffix=='runtime':ax.set_yscale('log')
            if suffix=='relative_skim':ax.axhline(100,c='.45',ls=':',lw=.8)
            ax.set(xlabel='Seed budget K',ylabel=ylabel,
                   title=f'{ds} {model}'+(f' n={n}' if n else '')+'; exploratory')
            ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=7)
            fig.tight_layout()
            filename=f'{slug(ds)}_{slug(model)}'+(f'_n{n}' if n else '')+'_'+suffix
            export_fig(fig,figdir/filename,paper=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,required=True,help='Original consolidate_publication summarize.py analysis/raw.csv')
    ap.add_argument('--timing',type=Path,required=True,help='Final 263-case local_timing_method_summary.csv')
    ap.add_argument('--horizons',type=Path,required=True,help='Completed real-network DMP horizon_results.csv')
    ap.add_argument('--paired',type=Path,default=None,help='Optional original paired_method_comparisons.csv')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--no-exploratory',action='store_true')
    args=ap.parse_args()
    for p in (args.raw,args.timing,args.horizons,args.paired):
        if p is not None and not p.is_file():raise FileNotFoundError(str(p))
    out=args.out.expanduser().resolve()
    for p in (args.raw,args.timing,args.horizons,args.paired):
        if p is not None and out.is_relative_to(p.resolve().parent):
            raise RuntimeError('Refusing output inside input source folder: '+str(out))
    if out.exists() and any(out.iterdir()):raise RuntimeError('Output directory is nonempty; use new --out: '+str(out))
    print('JOINING_ORIGINAL_AND_NEW_RESULTS',flush=True)
    rec,meta,hmap,qreps=prepare(args.raw,args.timing,args.horizons)
    out.mkdir(parents=True,exist_ok=True)
    t=out/'tables';f=out/'figures';t.mkdir();f.mkdir()
    sorted_recs=sorted(rec.values(),key=lambda r:(r['graph_kind'],r['dataset'],r['model'],r['n'],r['K'],r['graph_id'],r['method']))
    save(t/'case_level.csv',sorted_recs)
    detail,summary=pairwise_vs_skim(rec,meta)
    save(t/'pairwise_vs_skim_per_case.csv',detail)
    save(t/'pairwise_vs_skim_summary.csv',summary)
    for name,rows in groups_table(rec).items():save(t/(name+'.csv'),rows)
    horizon=horizon_tables(rec,hmap);save(t/'dmp_horizons_real.csv',horizon)
    par,par_counts=pareto(rec,meta)
    save(t/'empirical_pareto_case_level.csv',par)
    save(t/'empirical_pareto_counts.csv',par_counts)
    format_tex(t/'pairwise_vs_skim_all.tex',summary,'ALL')
    format_tex(t/'pairwise_vs_skim_synthetic.tex',summary,'synthetic')
    format_tex(t/'pairwise_vs_skim_real.tex',summary,'real')
    if args.paired:
        cp=original_paired(args.paired,rec)
        save(t/'original_paired_vs_skim_conditional.csv',cp)
    else:cp=[]
    # Store exact one-run-versus-three-run coverage and capped-run accounting.
    coverage=[]
    for m in ALL:
        vv=[r for r in rec.values() if r['method']==m]
        for scope in ('ALL','real','synthetic'):
            ss=[r for r in vv if scope=='ALL' or r['graph_kind']==scope]
            if not ss:continue
            coverage.append(dict(scope=scope,method=m,total_cases=len(ss),
                both_complete=sum(r['quality_time_comparable'] for r in ss),
                quality_available=sum(r['influence'] is not None for r in ss),
                timing_available=sum(r['runtime_seconds'] is not None for r in ss),
                local_rr_capped_with_time=sum(r['local_timing_capped_seconds'] is not None for r in ss),
                new_horizon_one_timing_rep=sum(r['runtime_source']=='one_local_horizon_selection' for r in ss)))
    save(t/'coverage_and_failures.csv',coverage)
    # Explicitly separate empirical capped-IMM seed sets from certified IMM.
    capped=[r for r in sorted_recs if r['method']=='IMM_e0.1' and r['capped_imm_status'] in CAP_STATUSES]
    save(t/'capped_imm_empirical.csv', [dict(graph_id=r['graph_id'],K=r['K'],dataset=r['dataset'],
         model=r['model'],graph_kind=r['graph_kind'],cap_status=r['capped_imm_status'],
         n_evaluated_reps=r['capped_imm_quality_repetitions'],n_local_timing_reps=r['capped_imm_runtime_repetitions'],
         mean_spread_10000_MC=r['capped_imm_influence'],median_local_capped_selection_s=r['capped_imm_runtime_seconds'],
         spread_pct_skim=r.get('capped_imm_spread_pct_skim'),
         runtime_div_skim=r.get('capped_imm_runtime_div_skim'),
         empirical_pair_complete=r['capped_imm_quality_time_available'],
         caveat='Resource cap reached; uncertified. MC and timing from independent runs.') for r in capped])
    print('PLOTTING_PAPER_FIGURES',flush=True)
    plot_family_tradeoff(rec,f)
    plot_synthetic_scaling(rec,f)
    plot_family_K(rec,f)
    plot_real_grid(rec,PLOT_LARGE,f,'accurate_methods')
    plot_real_grid(rec,(*DMP,SKIM,'IMM_e0.1'),f,'dmp_horizons')
    plot_large_K500_pareto(rec,f)
    if not args.no_exploratory:
        print('PLOTTING_EXPLORATORY_FIGURES',flush=True)
        plot_exploratory(rec,out/'exploratory')
    manifest=dict(input_files={str(p.resolve()):digest(p) for p in (args.raw,args.timing,args.horizons,args.paired) if p is not None},
        script=str(Path(__file__).resolve()),script_sha256=digest(__file__),python=sys.version,
        original_cases=len(meta),real_horizon_cases=len({k[:2] for k in hmap}),
        main_methods=list(MAIN),additional_real_horizons=list(NEW),original_paired_comparisons=len(cp),
        imm_local_capped_cases=sum(1 for r in rec.values() if r['method']=='IMM_e0.1' and r['local_timing_capped_seconds'] is not None),
        methodological_warnings=['IMM RR resource-cap runs must not be considered complete / favorable timing points.',
            'The new DMP T=1,3,4 timings are single local executions, not 3-repetition medians.',
            'DMP T=1,3,4 were evaluated only on 51 real configurations, never on synthetic configurations.',
            'Relative spread refers to empirical 10k-trial influence, not approximation-to-optimum.',
            'Capped IMM returned K-seed sets which were evaluated where available; capped points are distinguished with hollow diamonds, NEVER counted as completed IMM or included in certified-only tables.',
            'Original mean spreads and local timing values originate in separate runs.',
            'Stochastic method mean spread is across 3 selection repetitions; paired Monte Carlo SE conditional on selected sets.',
            'Paired DMP horizon differences vs T5 use the horizon experiment, not the independent baseline pairing.',
            'Across different K, observations are correlated and family medians are descriptive.'])
    (out/'ANALYSIS_PROVENANCE.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    (out/'README.md').write_text('''# Camera-ready analysis: more accurate influence-maximization methods

## Inputs and comparability

1. Original `publication_analysis_2026_11_08/analysis/raw.csv` is produced by the repository's `summarize.py` via `consolidate_publication.py`: 10,000 independent live-edge Monte Carlo trial indices per graph/K, reused across original seed sets with common random numbers. All three original selection repetitions must be `complete` to count as a full original-method quality point.
2. `publication_timing_local_final/local_timing_method_summary.csv` is the FINAL, same-PC three-repetition selection-only timing run: use `median_complete_seconds` only when `complete=3`. Do **not** use `median_capped_seconds` as successful runtime.
3. `publication_dmp_real_horizons/horizon_results.csv`: 51 real-world graph/K cases, five horizons, 10,000 paired Monte Carlo trials. DMP T=2,5 influence values are checked against the original MC raw.csv; T=1,3,4 timings are a SINGLE local selection (not three-repetition medians); DMP T=2,5 use the three-repetition local timing medians. Therefore treat the newly measured horizon runtime relative differences as preliminary until repeated.
4. The optional original `paired_method_comparisons.csv` supplies original paired MC differences relative to SKIM conditional on the originally selected seeds. Do not construct paired confidence intervals for new horizons versus original baselines from unrelated summary statistics. The new horizon file supports paired differences relative to DMP T=5.
5. **IMM eps=0.1:** only three-complete-repetition runs are included as valid runtime+quality points for certified-only comparison tables. A resource-capped run is NOT a certified IMM solution. However, the original resource-capped IMM runs often returned valid K-element seed sets that *were* evaluated in 10,000 MC trials; we show their **empirical** quality and their separate same-PC capped runtimes as hollow diamonds with dotted lines, visibly labeled `IMM (RR-capped; uncertified)`. This is not evidence of completed IMM performance or an approximation guarantee. Their quality and local timings originate in different selection runs. Cases lacking capped MC quality are NOT plotted. The `coverage_and_failures.csv` and `capped_imm_empirical.csv` tables give explicit accounting.
6. All calculations are read-only. No simulations, no new selections; graph IDs, budgets, method labels, datasets, diffusion models, and n are checked. The horizon CSV does not contain a graph SHA-256; the original horizon-run preflight verified those source graph hashes. No extrapolation across unobserved seeds or graphs.

## Interpreting comparisons

- `spread_pct_skim` is 100 * measured spread / measured SKIM spread **on the same graph and K**. Values above 100 are possible. It is NOT an approximation ratio to the unknown optimum.
- The original stochastic methods (SKIM, IMM) select three potentially different seed sets. Their quality is the mean over those three selections. This is different from MC variability conditional on the seeds.
- Synthetic graphs have only the original DMP T=2 and T=5. The other horizons appear *only* for real networks.
- The synthetic-family scatter panels show medians of **within-case** spread ratios and runtime ratios, separately. They are not mean absolute spread and do not establish an asymptotic complexity or a confidence interval.
- Repeated K on the same graph are dependent. Standard deviations or CIs across such rows would be pseudoreplication.
- The plotted runtimes are seed-selection time, not graph loading, native preprocessing, or MC evaluation. Native-method timings are not included in these more-accurate-method figures.
- The empirical Pareto frontier considers only the displayed algorithms and their completed runs. It does not provide a mathematical optimality certificate.

## Outputs

`tables/case_level.csv` exact graph/K/method joined values including status and runtime-source markers;
`tables/coverage_and_failures.csv` complete and capped counts;
`tables/capped_imm_empirical.csv` all resource-capped IMM cases, including cases without an MC quality estimate;
`tables/pairwise_vs_skim_{per_case,summary}.csv` matched quality/runtime comparison with exact denominators and estimated ties;
`tables/empirical_pareto_{case_level,counts}.csv` descriptive runtime-spread Pareto analysis;
`tables/synthetic_family_model.csv`, `synthetic_n_K.csv`, `real_model.csv`, `real_K.csv` aggregated case-balanced views;
`tables/dmp_horizons_real.csv` all 255 real horizon records, paired difference and nominal CI relative to DMP T=5;
`tables/original_paired_vs_skim_conditional.csv` (when supplied) original method-vs-SKIM nominal Monte Carlo intervals conditional on seed selection;
`tables/pairwise_vs_skim_{all,real,synthetic}.tex` LaTeX booktabs tables.

`figures/accurate_synthetic_family_tradeoff_heterogeneous.pdf`: descriptive 2x2 method tradeoff with x median runtime ratio to SKIM and y median spread ratio to SKIM, separately by ER/BA/SBM/WS;
`figures/accurate_synthetic_n_scaling_K20_{runtime,quality}.pdf`: controlled n scaling at fixed K=20, averaging available graph realizations;
`figures/accurate_synthetic_<family>_<model>_n100000_K_tradeoff.pdf`: synthetic K-scaling inspection;
`figures/accurate_methods_large_real_<model>_grid.pdf`: quality and runtime vs K for the more accurate methods, T=1/3/5 representative DMP horizons;
`figures/dmp_horizons_large_real_<model>_grid.pdf`: full five-horizon sensitivity analysis vs SKIM and IMM, with capped IMM clearly distinguished;
`figures/accurate_large_real_K500_frontier_<model>.pdf`: direct scatter for K=500 on Pokec, WikiTalk, YouTube;
`exploratory/`: per-real-dataset or per-synthetic-family/n PNG inspection plots for absolute influence, SKIM-relative quality, and selection time.

PDF and SVG are vector. PNG is for inspection. Figures and tables are proposals for camera-ready use and require manual review of labels, missingness, and the paper's presentation choices.
''',encoding='utf8')
    print('ACCURATE_METHODS_ANALYSIS_COMPLETE',json.dumps(dict(out=str(out),cases=len(meta),new_horizon_rows=len(hmap),
        joined_rows=len(rec),paired_vs_skim=len(detail),original_paired_vs_skim=len(cp),figure_files=len(list(f.glob('*'))),
        exploratory_files=len(list((out/'exploratory').glob('*.png'))) if not args.no_exploratory else 0)),flush=True)


if __name__=='__main__':main()
