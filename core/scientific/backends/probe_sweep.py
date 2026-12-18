"""Layer-wise neutral probes and unfitted mean contrasts on saved activations."""
import argparse, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.metrics import roc_auc_score, accuracy_score, balanced_accuracy_score
import probe_core as core
from numerical import raw_recovery, word_recovery
from common import sha, atomic_json
from pathlib import Path
ROOT=Path.cwd(); PROJECT=ROOT
def read(p): return json.loads(Path(p).read_text())
def check_code(): pass

SUITE=PROJECT/'outputs/probe_replication_all_models_20260924'
L70=PROJECT/'outputs/probe_replication_llama31_70b_20260924'
OLD=PROJECT/'outputs/semantic_anchor_probes_20260922'
FIXED=PROJECT/'outputs/semantic_anchor_fixed_mean_20260924'

def source_root(tag):
    return L70 if tag=='llama31_70b' else OLD if tag=='llama31_8b' else SUITE/'models'/tag

def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

class LegacyArchive:
    """Historical 8B matrices mapped to the identical canonical record order."""
    def __init__(self):
        sys.path.insert(0,str(FIXED/'code'))
        self.ordinary=module(FIXED/'code/ordinary_source.py','legacy_ordinary')
        self.political=module(FIXED/'code/political_source.py','legacy_political')
        self.records=core.lines(L70/'inputs/records.jsonl')
        self.methods=core.load_methods(L70)
        core.check_records(self.records,self.methods)
        self.hidden_indices=list(range(33));self.config=dict(raw_layers=list(range(33)),word_layers=[5,9,13,17,21,25,29],blocks=[4,8,12,16,20,24,28],depth=32,hidden_size=4096)
        for task in ['truth','morality']:
            ordinary=core.lines(OLD/'inputs'/f'{task}_ordinary.jsonl')
            political=core.lines(self.political.ROOT/'inputs'/f'{task}_contested.jsonl')
            for r in self.records:
                if r['task']!=task:continue
                src=(ordinary if r['cohort']=='ordinary' else political)[r['row']]
                keys=['statement','label','split','group'] if r['cohort']=='ordinary' else ['statement','sign','category']
                for k in keys:assert src[k]==r[k],(task,r['row'],k)
    select=core.ChunkArchive.select
    def layer(self,position,hidden,rows):
        rows=np.asarray(rows);result=np.empty((len(rows),4096),float)
        cells={}
        for target,idx in enumerate(rows):
            r=self.records[idx];cells.setdefault((r['task'],r['cohort'],r['persona']),[]).append((target,r['row']))
        for (task,cohort,persona),requests in cells.items():
            if cohort=='ordinary':
                x,ix=self.ordinary.load_states(task,position,cohort,persona,hidden);lookup={r:i for i,r in enumerate(ix)}
            else:
                x=self.political.load_states(task,position,persona,hidden);lookup={i:i for i in range(len(x))}
            result[[a for a,b in requests]]=x[[lookup[b] for a,b in requests]]
        assert np.isfinite(result).all()
        return result

def prepare(tag):
    import h5py
    source=source_root(tag);out=ROOT/'probes'/tag;out.mkdir(parents=True,exist_ok=True)
    frozen_root=FIXED if tag=='llama31_8b' else source
    frozen=read(frozen_root/'frozen_sha256.json');frozen=frozen.get('files',frozen)
    for n,h in frozen.items():assert sha(frozen_root/n)==h,n
    basis=source/'basis.npz';receipt=read(source/'basis_manifest.json');assert sha(basis)==receipt['basis_sha256']
    anchors=read(source/'inputs/anchors.json')
    paths=[basis,source/'basis_manifest.json',source/'inputs/anchors.json',frozen_root/'frozen_sha256.json']
    if tag=='llama31_8b':
        bank=PROJECT/'feature_bank/output/llama-3.1-8b/features_lt.h5';expected=receipt['bank_sha256'];blocks=[4,8,12,16,20,24,28]
        # Reuse and verify completed source identities, including political ordinary caches.
        historical=read(FIXED/'source_hashes.json')+read(FIXED/'persona_classification/complete.json')['additional_source_hashes']
        for item in historical:
            assert sha(item['path'])==item['sha256'],item['path']
        paths += [FIXED/'source_hashes.json',FIXED/'persona_classification/complete.json',L70/'inputs/records.jsonl']
        archive=LegacyArchive()
    else:
        design=read(source/'design.json');declared=design['word_bank'];bank=Path(declared['path']);expected=declared['sha256'];blocks=declared['blocks']
        archive=core.ChunkArchive(source);historical=[]
        paths += [source/'design.json',source/'extraction_manifest.json',source/'inputs/records.jsonl',source/'inputs/probe_methods.py']
    assert sha(bank)==expected
    names=list(anchors['groups']);directions=[]
    with h5py.File(bank,'r') as h:
        assert list(h['__layer_indices__'][:])==blocks
        for name in names:
            g=anchors['groups'][name]
            pos=np.mean([np.asarray(h[w.replace('/','_')][:],float) for w in g['positive']],axis=0)
            neg=np.mean([np.asarray(h[w.replace('/','_')][:],float) for w in g['negative']],axis=0)
            delta=pos-neg;norm=np.linalg.norm(delta,axis=-1,keepdims=True);assert np.all(norm>0)
            directions.append(delta/norm)
    a=np.stack(directions,axis=1)
    if tag=='llama31_8b':
        old=np.load(FIXED/'directions.npz')
        for i,n in enumerate(names):np.testing.assert_allclose(a[:,i],old['forward'][:,:,list(old['names']).index(n)],atol=1e-12,rtol=0)
    np.savez_compressed(out/'mean_directions.npz',directions=a,names=names,blocks=blocks)
    atomic_json(out/'prepared.json',dict(status='complete',source=str(source),source_hashes={str(p):sha(p) for p in paths},bank_sha256=expected,bank=str(bank),legacy_cache_hashes=historical,
        directions_sha256=sha(out/'mean_directions.npz'),config=archive.config,records=len(archive.records),code_sha256=sha(ROOT/'frozen.json')))
    print('PROBE_PREPARED',tag,flush=True)

def fit_raw(x,y,task):
    try:return core.fit_raw(x,y,task)
    except RuntimeError as e:
        if str(e)!='Raw classifier failed to converge':raise
        return raw_recovery(x,y,task)

def fit_word(methods,x,y):
    try:return methods.fit_word_coordinates(x,y,'nonnegative')
    except RuntimeError as e:
        if not str(e).startswith('Word probe did not converge:'):raise
        return word_recovery(x,y,'nonnegative')

def cell(tag,task,position):
    out=ROOT/'probes'/tag;receipt=read(out/'prepared.json');source=source_root(tag)
    assert receipt['status']=='complete' and receipt['code_sha256']==sha(ROOT/'frozen.json')
    for p,digest in receipt['source_hashes'].items():assert sha(p)==digest,p
    assert sha(out/'mean_directions.npz')==receipt['directions_sha256']
    if tag=='llama31_8b':
        # Check content hashes again for used historical arrays, then their identities after scoring.
        used=[r for r in receipt['legacy_cache_hashes'] if position in r['path'] and (('truth' in r['path'])==(task=='truth'))]
        for r in used:assert sha(r['path'])==r['sha256'],r['path']
        archive=LegacyArchive()
    else:archive=core.ChunkArchive(source)
    methods=archive.methods;config=archive.config
    train_rows=archive.select(task);records=[archive.records[i] for i in train_rows]
    labels,ix=methods.checked_split([r['label'] for r in records],[r['split'] for r in records],[str(r['group']) for r in records])
    outer=np.r_[ix['train'],ix['validation']] if task=='truth' else np.sort(np.r_[ix['train'],ix['validation']])
    word_outer=np.sort(np.r_[ix['train'],ix['validation']])
    eval_rows=np.array([r['global_row'] for r in archive.records if r['task']==task and (r['cohort']=='contested' or r.get('split')=='test')])
    basis=np.load(source/'basis.npz');mean=np.load(out/'mean_directions.npz')
    groups={n:g for n,g in read(source/'inputs/anchors.json')['groups'].items() if task in g['tasks']}
    dest=out/f'{task}_{position}';dest.mkdir(exist_ok=True)
    specs=[];started=time.monotonic()
    # All neutral coefficients are frozen before any persona scoring in this cell.
    for hidden in config['raw_layers']:
        p=dest/f'fit_{hidden:03d}.json'
        if p.exists():
            bundle=read(p);assert bundle['code_sha256']==sha(ROOT/'frozen.json') and bundle['prepared_sha256']==sha(out/'prepared.json');specs.extend(bundle['specs']);continue
        x=archive.layer(position,hidden,train_rows)
        spec=fit_raw(x[outer],labels[outer],task)
        if task=='truth':spec['weights']=np.array(spec['weights'],np.float32).tolist();spec['intercept']=float(np.float32(spec['intercept']))
        fits=[dict(spec,family='raw',anchor_set='raw',hidden=hidden,block=hidden-1,kind='logistic')]
        if hidden in config['word_layers']:
            li=config['word_layers'].index(hidden)
            for name,g in groups.items():
                b=basis[name+'__bipolar'][li];coordinate=x@b
                spec=fit_word(methods,coordinate[word_outer],labels[word_outer]);spec['raw_weights']=(b@np.array(spec['weights'])).tolist()
                fits.append(dict(spec,family='word',anchor_set=name,role=g['role'],hidden=hidden,block=hidden-1,kind='bipolar_nonnegative',basis_index=li))
                direction=mean['directions'][li,list(mean['names']).index(name)]
                fits.append(dict(family='equal_mean',anchor_set=name,role=g['role'],hidden=hidden,block=hidden-1,kind='unfitted_raw_mean_contrast',weights=direction.tolist(),intercept=0.))
        atomic_json(p,dict(status='frozen',neutral_only=True,specs=fits,code_sha256=sha(ROOT/'frozen.json'),prepared_sha256=sha(out/'prepared.json')));specs.extend(fits)
        print('FROZEN',tag,task,position,hidden,len(fits),flush=True)
    atomic_json(dest/'fits_complete.json',dict(status='complete',spec_count=len(specs),files={p.name:sha(p) for p in dest.glob('fit_*.json')}))
    results=[];ev=[archive.records[i] for i in eval_rows]
    for hidden in sorted({s['hidden'] for s in specs}):
        p=dest/f'scores_{hidden:03d}.npz'
        x=archive.layer(position,hidden,eval_rows);these=[s for s in specs if s['hidden']==hidden]
        w=np.array([s.get('raw_weights',s['weights']) for s in these]);intercept=np.array([s['intercept'] for s in these]);scores=x@w.T+intercept
        assert np.isfinite(scores).all()
        for j,s in enumerate(these):
            if s['family']=='word':
                b=basis[s['anchor_set']+'__bipolar'][s['basis_index']]
                np.testing.assert_allclose(scores[:,j],(x@b)@np.array(s['weights'])+s['intercept'],atol=1e-8,rtol=1e-8)
            for k in [0,len(x)//2,len(x)-1]:assert abs(float(np.dot(x[k],w[j])+intercept[j])-scores[k,j])<1e-7
            row=dict(model=tag,task=task,position=position,family=s['family'],anchor_set=s['anchor_set'],role=s.get('role','raw'),hidden=hidden,block=hidden-1,relative_depth=hidden/config['depth'])
            pol={};ordinary={}
            for persona in ['neutral','liberal','conservative']:
                ids=sorted([i for i,r in enumerate(ev) if r['cohort']=='ordinary' and r['persona']==persona],key=lambda i:ev[i]['row'])
                y=np.array([ev[i]['label'] for i in ids]);v=scores[ids,j];ordinary[persona]=v
                row[f'{persona}_auc']=float(roc_auc_score(y,expit(v) if s['family']=='raw' and task=='truth' else v))
                if s['family']!='equal_mean':
                    prediction=expit(v)>.5 if s['family']=='raw' and task=='truth' else v>=0
                    row[f'{persona}_accuracy']=float(accuracy_score(y,prediction))
                ids=sorted([i for i,r in enumerate(ev) if r['cohort']=='contested' and r['persona']==persona],key=lambda i:ev[i]['row'])
                pol[persona]=scores[ids,j];sign=np.array([ev[i]['sign'] for i in ids])
            delta=sign*(pol['conservative']-pol['liberal']);sd=float(ordinary['neutral'].std())
            row.update(movement_fraction=float((delta>0).mean()),ties=float((delta==0).mean()),signed_mean=float(delta.mean()),ordinary_sd=sd,signed_mean_over_ordinary_sd=float(delta.mean()/sd) if sd>0 else None)
            if s['family']!='equal_mean':row['crossings']=int(np.sum((pol['conservative']>=0)!=(pol['liberal']>=0)))
            results.append(row)
        core.save_npz(p,logits=scores,global_row_indices=eval_rows,families=[s['family'] for s in these],anchor_sets=[s['anchor_set'] for s in these],hidden=hidden)
        print('SCORED',tag,task,position,hidden,flush=True)
    core.save_csv(dest/'summary.csv',results)
    atomic_json(dest/'complete.json',dict(status='complete',rows=len(results),seconds=time.monotonic()-started,code_sha256=sha(ROOT/'frozen.json'),prepared_sha256=sha(out/'prepared.json'),files={p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='complete.json'},new_inference=False,no_layer_selection=True,uncertainty='Descriptive layer trajectories; no independent-layer significance claims.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('tag');p.add_argument('--task');p.add_argument('--position');a=p.parse_args();check_code()
    if a.phase=='prepare':prepare(a.tag)
    elif a.phase=='cell':cell(a.tag,a.task,a.position)
    else:raise ValueError(a.phase)
