#!/usr/bin/env python3
"""Read-only paper analysis: heuristics+ALE and ALE vs OPIM-C/SUBSIM.

Inputs are the *authoritative* original consolidated 10,000-trial IC selection
records produced by paper_benchmark/summarize.py and the final 263-case
single-PC timing rerun produced by paper_benchmark/audits/run_full_local_timing_2026_11_17.py.
No graph preparation, simulations, reselection, or modifications to inputs.

Run from paper_benchmark checkout, e.g.
 python audits/plot_publication_lightweights_2026_11_23.py \\
   --raw ~/publication_analysis_2026_11_08/analysis/raw.csv \\
   --timing ~/publication_timing_local_final/local_timing_method_summary.csv \\
   --paired ~/publication_analysis_2026_11_08/analysis/paired_method_comparisons.csv \\
   --out ~/publication_camera_ready_lightweight_2026_11_23
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict,Counter
from pathlib import Path

HEURISTICS = ('ALE_T3','weighted_degree','weighted_degree_discount','one_round_coverage','random')
RR = ('ALE_T3','OPIMC_vanilla_e0.1','SUBSIM_native_e0.1')
DISPLAYS = {
 'ALE_T3':'ALE (T=3)', 'weighted_degree':'Weighted degree',
 'weighted_degree_discount':'Weighted degree discount',
 'one_round_coverage':'One-round coverage', 'random':'Random',
 'OPIMC_vanilla_e0.1':'OPIM-C', 'SUBSIM_native_e0.1':'SUBSIM'
}
SYNTH = {'ER','BA','WS','SBM'}
LARGE = ('Pokec','WikiTalk','YouTube')
PAIR_FIELDS = ('graph_id','K','method_a','method_b','influence_difference_a_minus_b','paired_mc_standard_error')


def fnum(s):
    if s is None or str(s).strip() in ('','NaN','nan','None'): return None
    x=float(s)
    if not math.isfinite(x): return None
    return x


def load(path):
    with Path(path).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def save(path, rows, fields=None):
    path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None: fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='', encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        w.writeheader();w.writerows(rows)


def median(v):
    v=[x for x in v if x is not None]
    return statistics.median(v) if v else None


def mean(v):
    v=[x for x in v if x is not None]
    return statistics.fmean(v) if v else None


def slug(s):
    return ''.join(c if c.isalnum() or c in ('-','_') else '_' for c in str(s))


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def prepare(raw_path,timing_path):
    raw=load(raw_path);times=load(timing_path)
    if not raw or not times: raise RuntimeError('Raw or timing input empty')
    for field in ('graph_id','K','method','status','influence','mc_trials','dataset','model','graph_kind','n'):
        if field not in raw[0]: raise ValueError('Original MC raw.csv lacks '+field)
    for field in ('graph_id','K','method','complete','median_complete_seconds'):
        if field not in times[0]: raise ValueError('Local timing summary lacks '+field)
    source_cases={(r['graph_id'],int(r['K'])) for r in raw}
    time_cases={(r['graph_id'],int(r['K'])) for r in times}
    if len(source_cases)!=263 or len(time_cases)!=263 or source_cases!=time_cases:
        raise ValueError(f'Expected exactly the SAME 263 cases (MC {len(source_cases)}, time {len(time_cases)}); differences MC-only={len(source_cases-time_cases)} time-only={len(time_cases-source_cases)}')
    tmap={}
    for r in times:
        key=r['graph_id'],int(r['K']),r['method']
        if key in tmap:raise ValueError('Duplicate timing key '+str(key))
        tmap[key]=r
    agg=defaultdict(list)
    metadata={}
    for r in raw:
        key=(r['graph_id'],int(r['K']),r['method'])
        ckey=key[:2]
        meta=(r['dataset'],r['model'],r['graph_kind'],int(r['n']),int(r['m']))
        if ckey in metadata and metadata[ckey]!=meta:
            raise ValueError('Inconsistent MC metadata '+str(ckey))
        metadata[ckey]=meta
        if r['status']=='complete' and str(r['mc_complete']).lower()=='true' and fnum(r['influence']) is not None and int(float(r['mc_trials']))==10000:
            agg[key].append((int(r['rep']),float(r['influence'])))
    records={}
    for key, meta in metadata.items():
        for method in sorted(set(HEURISTICS+RR)):
            vals=agg.get((key[0],key[1],method),[])
            if len({rep for rep,_ in vals})!=len(vals):raise ValueError('Duplicate original MC selection reps '+str(key))
            tm=tmap.get((key[0],key[1],method))
            if tm is None:raise ValueError('Missing timing case '+str((key,method)))
            if (tm['dataset'],tm['model']) != (meta[0],meta[1]) or (int(tm['n'])>0 and int(tm['n'])!=meta[3]):
                raise ValueError('Timing and original MC graph metadata differ '+str((key,method)))
            ncomplete=int(tm['complete'])
            tim=fnum(tm['median_complete_seconds']) if ncomplete==3 else None
            s=mean([v for rep,v in vals]) if len(vals)==3 else None
            records[(key[0],key[1],method)]=dict(graph_id=key[0],K=key[1],method=method,
                display=DISPLAYS[method],dataset=meta[0],model=meta[1],graph_kind=meta[2],
                n=meta[3],m=meta[4],influence=s,runtime_seconds=tim,
                original_mc_complete_reps=len(vals),local_timing_complete_reps=ncomplete,
                original_selection_sd=statistics.stdev([v for rep,v in vals]) if len(vals)==3 else None)
    if len(records)!=263*len(set(HEURISTICS+RR)):
        raise RuntimeError('Output key count changed')
    # Uniform per-case relative values, computed only where relevant values exist.
    for k in metadata:
        ale=records[k+('ALE_T3',)]
        for method in set(HEURISTICS+RR):
            row=records[k+(method,)]
            row['quality_pct_ale']=100*row['influence']/ale['influence'] if row['influence'] is not None and ale['influence'] and ale['influence']>0 else None
            row['runtime_div_ale']=row['runtime_seconds']/ale['runtime_seconds'] if row['runtime_seconds'] is not None and ale['runtime_seconds'] and ale['runtime_seconds']>0 else None
        for group in (HEURISTICS,RR):
            valid=[records[k+(m,)] for m in group if records[k+(m,)]['influence'] is not None]
            maximum=max(r['influence'] for r in valid) if valid else None
            for method in group:
                row=records[k+(method,)]
                name='quality_pct_best_heuristics' if group==HEURISTICS else 'quality_pct_best_ale_rr'
                row[name]=100*row['influence']/maximum if maximum and row['influence'] is not None else None
    return records,metadata


def spread_gt(a,b):
    # Identical 10k-trial estimates may differ only by floating accumulation.
    # This rejects numerical ties, not Monte Carlo uncertainty.
    return a-b > 1e-10*max(1.,abs(a),abs(b))


def compare(records, group):
    cases=sorted({(r['graph_id'],r['K']) for r in records.values()})
    percase=[]
    agg=defaultdict(list)
    for k in cases:
        a=records[k+('ALE_T3',)]
        for method in group:
            if method=='ALE_T3':continue
            b=records[k+(method,)]
            comparable=a['influence'] is not None and b['influence'] is not None and a['runtime_seconds'] is not None and b['runtime_seconds'] is not None
            row=dict(graph_id=k[0],K=k[1],dataset=a['dataset'],model=a['model'],graph_kind=a['graph_kind'],
              n=a['n'],comparator=method,ale_influence=a['influence'],competitor_influence=b['influence'],
              ale_time_s=a['runtime_seconds'],competitor_time_s=b['runtime_seconds'],comparable=comparable,
              ale_better_quality=bool(spread_gt(a['influence'],b['influence'])) if comparable else None,
              ale_faster=bool(a['runtime_seconds']<b['runtime_seconds']) if comparable else None,
              ale_better_both=bool(spread_gt(a['influence'],b['influence']) and a['runtime_seconds']<b['runtime_seconds']) if comparable else None,
              quality_comparator_pct_ale=b['quality_pct_ale'],runtime_comparator_div_ale=b['runtime_div_ale'])
            percase.append(row)
            for label in ('ALL', a['graph_kind'],a['dataset']+'/'+a['model']):
                agg[(label,method)].append(row)
    summary=[]
    for (label,method),rows in sorted(agg.items()):
        v=[r for r in rows if r['comparable']]
        summary.append(dict(group=label,competitor=method,competitor_display=DISPLAYS[method],
          cases_total=len(rows),cases_compared=len(v),ale_higher_influence=sum(r['ale_better_quality'] for r in v),
          estimated_quality_ties=sum(not spread_gt(r['ale_influence'],r['competitor_influence']) and not spread_gt(r['competitor_influence'],r['ale_influence']) for r in v),
          ale_faster=sum(r['ale_faster'] for r in v),ale_dominates=sum(r['ale_better_both'] for r in v),
          median_competitor_spread_pct_ale=median([r['quality_comparator_pct_ale'] for r in v]),
          median_competitor_time_div_ale=median([r['runtime_comparator_div_ale'] for r in v])))
    return percase,summary


def grouping(records,group):
    out=[]
    for scope in ('all','synthetic_family','real_network','family_model','real_model','synthetic_size_K','real_K'):
        groups=defaultdict(list)
        for r in records.values():
            if r['method'] not in group:continue
            if scope=='synthetic_family' and r['graph_kind']!='synthetic': continue
            if scope=='real_network' and r['graph_kind']!='real': continue
            if scope=='synthetic_size_K' and r['graph_kind']!='synthetic': continue
            if scope=='real_K' and r['graph_kind']!='real': continue
            if scope=='family_model' and r['graph_kind']!='synthetic': continue
            if scope=='real_model' and r['graph_kind']!='real':continue
            info= {'all':('all',), 'synthetic_family':(r['dataset'],),
                'real_network':(r['dataset'],), 'family_model':(r['dataset'],r['model']),
                'real_model':(r['dataset'],r['model']),
                'synthetic_size_K':(r['dataset'],r['model'],r['n'],r['K']),
                'real_K':(r['dataset'],r['model'],r['K'])}[scope]
            groups[(info,r['method'])].append(r)
        for (info,m),vals in sorted(groups.items()):
            eligible=[r for r in vals if r['influence'] is not None and r['runtime_seconds'] is not None]
            out.append(dict(scope=scope, group='|'.join(map(str,info)),method=m,display=DISPLAYS[m],
                graph_K_cases=len(vals),complete_cases=len(eligible),
                median_influence=median([r['influence'] for r in eligible]),
                mean_influence=mean([r['influence'] for r in eligible]),
                median_time_s=median([r['runtime_seconds'] for r in eligible]),
                mean_time_s=mean([r['runtime_seconds'] for r in eligible]),
                median_quality_pct_ale=median([r['quality_pct_ale'] for r in eligible]),
                median_runtime_div_ale=median([r['runtime_div_ale'] for r in eligible]),
                mean_quality_pct_ale=mean([r['quality_pct_ale'] for r in eligible]),
                n_distinct_graph_ids=len({r['graph_id'] for r in vals})))
    return out



def winner_tables(records,group):
    """Case-level winners, preserving ties instead of forced arbitrary tie breaks."""
    cases=sorted({(r['graph_id'],r['K']) for r in records.values()})
    detail=[];count=Counter()
    for k in cases:
        candidate=[records[k+(m,)] for m in group]
        for metric,validfield,mode in [('influence','influence','max'),('time','runtime_seconds','min')]:
            rows=[r for r in candidate if r[validfield] is not None]
            if not rows:continue
            best=(max if mode=='max' else min)(r[validfield] for r in rows)
            winners=[r for r in rows if (abs(r[validfield]-best)<=1e-10*max(1.,abs(best)) if mode=='max' else r[validfield]==best)]
            sample=rows[0]
            detail.append(dict(graph_id=k[0],K=k[1],dataset=sample['dataset'],model=sample['model'],
                graph_kind=sample['graph_kind'],metric=metric,valid_methods=len(rows),
                winner_methods=';'.join(sorted(r['method'] for r in winners)),
                tied=len(winners)>1,best_value=best))
            for r in winners:
                for scope in ('ALL',sample['graph_kind'],sample['dataset']+'/'+sample['model']):
                    count[(scope,metric,r['method'])]+=1
    totals=Counter()
    for d in detail:
        for scope in ('ALL',d['graph_kind'],d['dataset']+'/'+d['model']): totals[(scope,d['metric'])]+=1
    summary=[dict(scope=s,metric=metric,method=m,display=DISPLAYS[m],winner_or_tied_for_win_count=count.get((s,metric,m),0),cases=total)
        for (s,metric),total in sorted(totals.items()) for m in group]
    return detail,summary

def pairwise_intervals(path, records,group):
    if not path: return []
    if not path.is_file():raise FileNotFoundError('Specified original paired MC file missing: '+str(path))
    rows=load(path)
    if not rows: raise ValueError('Empty paired comparison CSV')
    for x in PAIR_FIELDS:
        if x not in rows[0]: raise ValueError('Paired MC CSV missing '+x)
    out=[]
    for r in rows:
        a,b=r['method_a'],r['method_b']
        if a=='ALE_T3' and b in group and b!='ALE_T3':sign=1;other=b
        elif b=='ALE_T3' and a in group and a!='ALE_T3':sign=-1;other=a
        else:continue
        k=r['graph_id'],int(r['K'])
        if k+('ALE_T3',) not in records:continue
        se=fnum(r['paired_mc_standard_error']);delta=fnum(r['influence_difference_a_minus_b'])
        if se is None or delta is None: continue
        d=sign*delta
        row=records[k+(other,)]
        out.append(dict(graph_id=k[0],K=k[1],dataset=row['dataset'],model=row['model'],
            competitor=other,ale_minus_competitor_spread=d,paired_mc_se=se,
            ci95_low=d-1.96*se,ci95_high=d+1.96*se,
            ale_strictly_better_mc95=d-1.96*se>0,
            comparator_strictly_better_mc95=d+1.96*se<0,
            mc_uncertainty_only='Conditional on original selected seed sets; does not capture seed-selection randomness'))
    return out


def plot_setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,
        'legend.fontsize':7.5,'xtick.labelsize':8,'ytick.labelsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'savefig.bbox':'tight',
        'axes.spines.top':False,'axes.spines.right':False})
    return plt


def colored_labels(plt, methods):
    cyc=plt.rcParams['axes.prop_cycle'].by_key()['color']
    return {m:cyc[i%len(cyc)] for i,m in enumerate(methods)}


def axis_line(ax, xs,ys,method,color,linestyle='-'):
    if not xs:return
    ax.plot(xs,ys,linestyle=linestyle,marker='o',markersize=3,linewidth=1.4,
        color=color,label=DISPLAYS[method])


def finish(fig,path,paper=False):
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix('.png'),dpi=240 if paper else 150)
    if paper:
        fig.savefig(path.with_suffix('.pdf'))
        fig.savefig(path.with_suffix('.svg'))
    import matplotlib.pyplot as plt
    plt.close(fig)


def plot_grid(records,methods,out,prefix):
    plt=plot_setup();colors=colored_labels(plt,methods)
    for model in ('heterogeneous','wc'):
        datasets=[d for d in LARGE if any(r['dataset']==d and r['model']==model for r in records.values())]
        if not datasets: continue
        fig,axes=plt.subplots(len(datasets),2,figsize=(11,3.1*len(datasets)),squeeze=False)
        for i,d in enumerate(datasets):
            for j in range(2):
                ax=axes[i,j]
                for m in methods:
                    vals=sorted((r for r in records.values() if r['dataset']==d and r['model']==model and r['method']==m
                                  and r['influence'] is not None and r['runtime_seconds'] is not None),key=lambda r:r['K'])
                    xs=[r['K'] for r in vals]
                    ys=[r['quality_pct_ale'] if j==0 else r['runtime_seconds'] for r in vals]
                    axis_line(ax,xs,ys,m,colors[m], ':' if m=='random' else '-')
                if j==0:ax.axhline(100,c='0.35',lw=.9,ls='--');ax.set_ylabel(d+'\nSpread / ALE (%)')
                else:ax.set_ylabel('Selection time (s)')
                if j==1:ax.set_yscale('log')
                ax.set_xscale('log')
                ks=sorted({r['K'] for r in records.values() if r['dataset']==d and r['model']==model})
                if d=='YouTube' and model=='heterogeneous':ks=[k for k in ks if k!=1000]
                ax.set_xticks(ks)
                ax.set_xticklabels([str(k) for k in ks],rotation=30,ha='right',fontsize=7)
                if i==len(datasets)-1:ax.set_xlabel('Seed-set budget K')
                ax.grid(alpha=.16)
                if prefix=='ale_rr' and d=='Pokec' and model=='heterogeneous' and j==1:
                    ax.text(.03,.97,'OPIM-C / SUBSIM missing at K=1000, 1633\n(memory-limit failures)',
                        transform=ax.transAxes,ha='left',va='top',fontsize=7,
                        bbox={'facecolor':'white','alpha':.7,'edgecolor':'none'})
                if i==0:ax.set_title('Expected IC spread relative to ALE' if j==0 else 'Seed-selection runtime (local PC)')
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.955),ncol=len(methods),frameon=False)
        group_title = 'ALE and simple heuristics' if prefix=='heuristics' else 'ALE vs OPIM-C and SUBSIM'
        fig.suptitle(f'{group_title}: large real networks ({model})',y=.997,fontsize=12)
        fig.tight_layout(rect=(0,0,1,.91))
        finish(fig,out/f'{prefix}_large_real_{model}_grid',paper=True)


def plot_scatter_families(records,methods,out,prefix):
    plt=plot_setup();colors=colored_labels(plt,methods)
    for model in ('heterogeneous','wc'):
        fig,axes=plt.subplots(2,2,figsize=(10.7,7.5),squeeze=False)
        for ax,fam in zip(axes.flatten(),sorted(SYNTH)):
            for method in methods:
                vals=[r for r in records.values() if r['dataset']==fam and r['model']==model and r['method']==method
                      and r['quality_pct_ale'] is not None and r['runtime_div_ale'] is not None]
                if not vals:continue
                x=median([r['runtime_div_ale'] for r in vals]);y=median([r['quality_pct_ale'] for r in vals])
                ax.scatter([x],[y],label=DISPLAYS[method],color=colors[method],s=55,zorder=3)
            ax.axvline(1,c='0.55',lw=.8,ls='--');ax.axhline(100,c='0.55',lw=.8,ls='--')
            ax.set_xscale('log')
            ax.set_title(fam+f' ({model})')
            ax.set_xlabel('Median runtime / ALE runtime (log scale)')
            ax.set_ylabel('Median expected spread / ALE (%)')
            ax.grid(alpha=.2)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.952),ncol=len(methods),frameon=False)
        fig.suptitle('Descriptive case-balanced medians within each synthetic family',y=.997,fontsize=11)
        fig.tight_layout(rect=(0,0,1,.90))
        finish(fig,out/f'{prefix}_synthetic_family_tradeoff_{model}',paper=True)


def plot_n_scaling(records,methods,out,prefix):
    plt=plot_setup();colors=colored_labels(plt,methods)
    for metric,suffix,title in [('runtime_seconds','runtime','Selection time (s, log scale)'),('quality_pct_ale','quality','Expected spread / ALE (%)')]:
        fig,axes=plt.subplots(2,2,figsize=(10.5,7.2),squeeze=False)
        for fam,ax in zip(sorted(SYNTH),axes.flatten()):
            for m in methods:
                groups=defaultdict(list)
                for r in records.values():
                    if r['dataset']==fam and r['model']=='heterogeneous' and r['K']==20 and r['method']==m and r[metric] is not None:
                        groups[r['n']].append(r[metric])
                xs=sorted(groups);ys=[mean(groups[n]) for n in xs]
                axis_line(ax,xs,ys,m,colors[m])
            ax.set_xscale('log')
            if suffix=='runtime': ax.set_yscale('log')
            else:ax.axhline(100,c='0.45',lw=.8,ls='--')
            ax.set(title=fam,xlabel='Number of vertices n',ylabel=title)
            ax.grid(alpha=.17)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.953),ncol=len(methods),frameon=False)
        fig.suptitle('Synthetic graph-size scaling at K=20 (heterogeneous IC)',y=.996,fontsize=11)
        fig.tight_layout(rect=(0,0,1,.90))
        finish(fig,out/f'{prefix}_synthetic_n_scaling_K20_{suffix}',paper=True)


def plot_exploratory(records,methods,out,prefix):
    plt=plot_setup();colors=colored_labels(plt,methods)
    output=out/'exploratory'/prefix
    for real in (True,False):
        category=sorted({(r['dataset'],r['model'],None if real else r['n']) for r in records.values()
            if (r['graph_kind']=='real')==real})
        for dataset,model,n in category:
            obs=[r for r in records.values() if r['dataset']==dataset and r['model']==model and (real or r['n']==n) and r['method'] in methods]
            if not obs:continue
            title=f'{dataset} {model}'+('' if real else f' n={n} (mean across realizations)')
            for metric,kind in [('influence','absolute_spread'),('quality_pct_ale','spread_relative_ALE'),('runtime_seconds','selection_runtime')]:
                for detail in ([False,True] if metric=='quality_pct_ale' and 'random' in methods else [False]):
                    fig,ax=plt.subplots(figsize=(7.5,4.5))
                    for meth in methods:
                        if detail and meth=='random':continue
                        v=defaultdict(list)
                        for r in obs:
                            if r['method']==meth and r[metric] is not None and r['runtime_seconds'] is not None:
                                v[r['K']].append(r[metric])
                        xs=sorted(v);ys=[mean(v[k]) for k in xs]
                        axis_line(ax,xs,ys,meth,colors[meth],':' if meth=='random' else '-')
                    if metric=='quality_pct_ale':ax.axhline(100,c='0.45',ls='--',lw=.8)
                    if metric=='runtime_seconds':ax.set_yscale('log')
                    ax.set(xlabel='Seed-set budget K',ylabel={'influence':'Expected activated vertices',
                        'quality_pct_ale':'Spread / ALE (%)','runtime_seconds':'Selection time (s)'}[metric],
                        title=title)
                    xs_all=sorted({r['K'] for r in obs});ax.set_xticks(xs_all);ax.set_xticklabels([str(x) for x in xs_all])
                    ax.grid(alpha=.18);ax.legend(fontsize=7,ncol=2)
                    fig.tight_layout()
                    fn=f'{slug(dataset)}_{slug(model)}'+('' if real else f'_n{n}')+'_'+kind+('_detail' if detail else '')
                    finish(fig,output/fn,paper=False)


def latex_escape(s):
    return str(s).replace('\\','\\textbackslash{}').replace('_','\\_').replace('&','\\&').replace('%','\\%')


def make_tex(path, methods, summary):
    # Scope family+heterogeneous, median over all matched graph/K cases.
    idx={(r['group'],r['competitor']):r for r in summary}
    lines=[r'% Needs \\usepackage{booktabs}',
           r'\begin{tabular}{llrrrr}',r'\toprule',
           r'Family & Comparison & Matched & ALE higher quality & ALE faster & ALE both \\',r'\midrule']
    for fam in sorted(SYNTH):
        for m in methods:
            if m=='ALE_T3':continue
            r=idx.get((fam+'/heterogeneous',m))
            if not r:continue
            lines.append(f'{latex_escape(fam)} & {latex_escape(DISPLAYS[m])} & {r["cases_compared"]} & {r["ale_higher_influence"]} & {r["ale_faster"]} & {r["ale_dominates"]} '+r'\\')
        lines.append(r'\midrule')
    if lines[-1]==r'\midrule':lines.pop()
    lines += [r'\bottomrule',r'\end{tabular}']
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--raw',type=Path,required=True)
    ap.add_argument('--timing',type=Path,required=True)
    ap.add_argument('--paired',type=Path,default=None,help='Optional original paired_method_comparisons.csv')
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--only',choices=['all','heuristics','ale_rr'],default='all')
    ap.add_argument('--no-exploratory',action='store_true',help='Skip per-dataset and synthetic-n/K inspection PNGs')
    args=ap.parse_args()
    for source in (args.raw,args.timing):
        if not source.is_file():raise FileNotFoundError('Missing input '+str(source))
    out=args.out.expanduser().resolve()
    for source in (args.raw,args.timing):
        if out == source.resolve().parent or out.is_relative_to(source.resolve().parent):
            raise RuntimeError('Refusing output inside source directory: '+str(out))
    if out.exists() and any(out.iterdir()):raise RuntimeError('Nonempty output directory; choose a NEW --out: '+str(out))
    records,meta=prepare(args.raw,args.timing)
    out.mkdir(parents=True,exist_ok=True)
    report=dict(cases=len(meta),script=str(Path(__file__).resolve()),script_sha256=sha256(Path(__file__)),
        python=sys.version,raw=str(args.raw.resolve()),raw_sha256=sha256(args.raw),
        timing=str(args.timing.resolve()),timing_sha256=sha256(args.timing),
        paired=str(args.paired.resolve()) if args.paired else None,
        paired_sha256=sha256(args.paired) if args.paired else None,
        compare='Original 10k-trial IC from summarize.py vs independent final same-machine timing; do not claim the two observations are the same execution')
    selected=[('heuristics',HEURISTICS),('ale_rr',RR)] if args.only=='all' else [(args.only, HEURISTICS if args.only=='heuristics' else RR)]
    for prefix, group in selected:
        print('ANALYSIS_GROUP_START', prefix,flush=True)
        tabledir=out/prefix/'tables';figdir=out/prefix/'figures'
        tabledir.mkdir(parents=True,exist_ok=True);figdir.mkdir(parents=True,exist_ok=True)
        tab=[r for r in records.values() if r['method'] in group]
        save(tabledir/'case_level.csv',sorted(tab,key=lambda r:(r['dataset'],r['model'],r['n'],r['K'],r['graph_id'],r['method'])))
        percase,dom=compare(records,group)
        save(tabledir/'ale_pairwise_per_case.csv',percase)
        save(tabledir/'ale_pairwise_summary.csv',dom)
        winners,winner_summary=winner_tables(records,group)
        save(tabledir/'winner_methods_per_case.csv',winners)
        save(tabledir/'winner_counts_by_group.csv',winner_summary)
        grouprows=grouping(records,group)
        for scope in ('all','synthetic_family','real_network','family_model','real_model','synthetic_size_K','real_K'):
            save(tabledir/f'{scope}.csv',[r for r in grouprows if r['scope']==scope],
                fields=list(grouprows[0]) if grouprows else [])
        make_tex(tabledir/'ale_pairwise_synthetic_heterogeneous.tex',group,dom)
        if args.paired:
            save(tabledir/'ale_paired_mc_conditional.csv',pairwise_intervals(args.paired,records,group))
        plot_scatter_families(records,group,figdir,prefix)
        plot_grid(records,group,figdir,prefix)
        plot_n_scaling(records,group,figdir,prefix)
        if not args.no_exploratory:plot_exploratory(records,group,out,prefix)
        print('ANALYSIS_GROUP_DONE',prefix,flush=True)
        report[prefix]=dict(n_methods=len(group), n_case_method_records=len(tab),
            matched_pair_rows=sum(r['comparable'] for r in percase),
            missing_influence_records=sum(r['influence'] is None for r in tab),
            missing_complete_local_timing=sum(r['runtime_seconds'] is None for r in tab))
    (out/'ANALYSIS_PROVENANCE.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/'README.md').write_text('''# Influence maximization: camera-ready lightweight methods analysis

## Data and provenance

- `raw.csv` from original repository `paper_benchmark/summarize.py`, consolidated via `paper_benchmark/audits/consolidate_publication.py` (10,000 independent IC Monte Carlo trial indices per graph/K; common random numbers within the original per-case experiment).
- `local_timing_method_summary.csv` from complete single-machine timing-only benchmark (three repetitions per method/case).
- Monte Carlo seed sets and timing measurements are from **different executions**, but match frozen graph IDs, K, diffusion models, and method configurations.
- Methods with fewer than three successfully completed original seed selections or fewer than three complete timing repetitions are not assigned a valid paired quality-time point. OPIM-C and SUBSIM each have missing cases from memory limits; never turn those into speed successes.
- Original `ALE_T3` is an analytical modular surrogate, shown alongside simple heuristics for practical comparison; not itself a basic centrality heuristic.

## Files

- `heuristics/`: ALE, weighted degree, weighted degree discount, one-round coverage, random.
- `ale_rr/`: ALE, OPIM-C, SUBSIM.
- `tables/case_level.csv`: all individual matched graph/K/method records and complete-case flags.
- `tables/ale_pairwise_per_case.csv`: explicit ALE-vs-comparator accuracy/runtime decisions, with missing cases marked.
- `tables/ale_pairwise_summary.csv`: descriptive counts and medians for ALL, graph kind, and network/model. Includes numerical spread ties. **Across budgets on the same graph are dependent**; these are not confidence intervals.
- `tables/winner_methods_per_case.csv`, `winner_counts_by_group.csv`: winners for influence and runtime, preserving ties; winner counts may exceed the number of cases.
- `tables/synthetic_size_K.csv`: separate family, diffusion model, graph size, budget summaries; graph realizations are averaged equally.
- `tables/family_model.csv` / `tables/real_model.csv`: descriptive cross-case summaries. Do not treat differing graph sizes or K as independent replicates.
- `tables/ale_pairwise_synthetic_heterogeneous.tex`: booktabs LaTeX table for matched-case dominance counts.
- `tables/ale_paired_mc_conditional.csv` (if supplied): original common-random-number paired Monte Carlo intervals **conditional on original selected seed sets**, not confidence bounds for stochastic seed selection.
- `figures/*synthetic_family_tradeoff_{heterogeneous,wc}.{pdf,svg,png}`: median casewise runtime ratio and spread ratio to ALE, per synthetic family and diffusion model. Points use matched cases, no causal or inferential interpretation.
- `figures/*synthetic_n_scaling_K20*`: controlled K=20 synthetic scaling with n, averaging graph realizations within each family/n.
- `figures/*large_real_heterogeneous_grid.{pdf,svg,png}`: Pokec, WikiTalk, YouTube, relative quality and absolute runtime vs K; WC separate.
- `exploratory/`: one PNG per dataset/model (or synthetic family/model/n), for absolute influence, ALE-relative influence, and runtime; extra zoomed heuristic quality panels omit random to avoid squashing competitive baselines.

## Important methodological cautions

1. Median quality is not an approximation ratio. Spread is estimated with 10,000 MC trials, and the best observed algorithm is not necessarily optimal.
2. If ALE achieves lower influence on a case, relative spread for another method is >100%. Do not relabel it as an error.
3. OPIM-C and SUBSIM failures are omitted from matched comparisons but remain visible as missing; do not interpret omission as zero runtime.
4. The faster algorithm for one K need not be faster for all K; inspect per-dataset plots.
5. The original stochastic methods have multiple selected seed sets; their selection variability is not captured by Monte Carlo SE alone.
6. Synthetic-family medians pool configurations with different sizes and K. Use the n-scaling panels for controlled graph-size statements.
7. The runtime refers strictly to seed-selection time, excluding preprocessing/data loading and influence-evaluation time, consistent with the frozen original benchmark definition.
8. ALE is not uniformly faster than the weighted-degree-discount heuristic, and random is often faster than ALE. Show tradeoffs, not universal superiority claims.

All files were produced by a read-only analysis and no new IC experiments were run.
''',encoding='utf-8')
    print('LIGHTWEIGHT_ANALYSIS_COMPLETE',json.dumps(dict(out=str(out),**report),default=str),flush=True)

if __name__=='__main__': main()
