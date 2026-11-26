# Standalone paper benchmark vendored code. PROVENANCE: stable SHA256-seeded reproducibility.
# Source: research branch experiment/deepim-cora-native-audit.
"""Shared durable-run and reproducibility helpers."""
import csv,hashlib,json,os,time,subprocess,platform,sys
from pathlib import Path
import numpy as np

def stable_seed(*args):
    return int(hashlib.sha256('|'.join(map(str,args)).encode()).hexdigest()[:8],16)%(2**31-1)

def append_csv(path,record):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    columns=list(record)
    with path.open('a',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns)
        if f.tell()==0:writer.writeheader()
        writer.writerow(record);f.flush();os.fsync(f.fileno())

def known_cases(path):
    p=Path(path)
    if not p.exists():return set()
    with p.open(newline='') as f:return {r['case_id'] for r in csv.DictReader(f)}

def config_guard(out,script,args,exclude=('out','hours','resume')):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cfg={k:v for k,v in vars(args).items() if k not in exclude}
    h=hashlib.sha256()
    for name in ('base_engine.py','base_datasets.py','scaling_graphs.py','optimized_dmp.py',
                 'prob_engine.py',script,'common.py'):
        h.update((Path(__file__).parent/name).read_bytes())
    h.update(json.dumps(cfg,sort_keys=True).encode())
    ident=h.hexdigest()[:16]
    path=out/'config.json'
    if path.exists():
        old=json.loads(path.read_text())
        if old['signature']!=ident:raise RuntimeError('Different configuration/source for this output folder; choose a fresh --out directory')
    else:
        path.write_text(json.dumps({'signature':ident,'args':cfg,'source_sha256':h.hexdigest(),
            'python':sys.version,'host':platform.node(),'platform':platform.platform(),
            'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2))
    return ident

def warmup(graph_from_edges,prepare_graph,gradient,imm,evaluate):
    s=np.array([0,1,2,2],np.int32);d=np.array([1,2,3,0],np.int32)
    g=prepare_graph(graph_from_edges(4,s,d,np.full(4,0.1)))
    x=np.zeros(4);x[0]=1
    gradient(g,x,2,'reference');gradient(g,x,2,'optimized')
    imm(g,1,epsilon=.8,ell=1,seed=31,max_rr_sets=30000,max_rr_members=100000,timeout_seconds=15)
    evaluate(g,[0],[1],5,123)
