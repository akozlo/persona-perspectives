"""Three-depth extension of the frozen all-33 steering protocol."""
import argparse, json, os, time
from pathlib import Path
import numpy as np
from common import sha, atomic_json

ROOT=Path(__file__).resolve().parents[1]
PROJECT=ROOT.parents[2]
BASE=ROOT
BIG=PROJECT/'outputs/all33_fast_llama70b_20260924'
PERSONAS=['liberal','conservative']

def read(p):return json.loads(Path(p).read_text())
def check_code():
    for name,digest in read(ROOT/'frozen.json').items():
        assert sha(ROOT/name)==digest,name

def paths(tag):
    old=BASE
    return old,old/'inputs/models'/tag,ROOT/'steering'/tag

def prepare(tag):
    import h5py
    old,prior,out=paths(tag);out.mkdir(parents=True,exist_ok=True)
    d=read(prior/'design.json');selection=read(old/'selection.json')
    assert selection['evaluation_count']==1000 and selection['readout']=='full_string_logodds'
    assert not set(selection['pilot_indices']) & set(selection['evaluation_indices'])
    assert selection['evaluation_indices']==read(BASE/'selection.json')['evaluation_indices']
    sources={str(p):sha(p) for p in [prior/'design.json',prior/'geometry.npz',prior/'sample.json',old/'selection.json']}
    raw=[]
    meta=read(PROJECT/f'iclr/paper/data/geometry/{tag}.json')
    layers=meta['layers'];take=[3,4,5]
    for persona in PERSONAS:
        if tag in ['llama31_8b','llama31_70b']:
            if tag=='llama31_8b':
                p=PROJECT/f'iclr/01_semantic_axes/runs/llama31_8b_lt_unigrams/axes/lt/{persona}/vectors.npz'
                assert sha(p)==meta['sources_sha256'][str(p.relative_to(PROJECT))]
            else:
                p=PROJECT/f'outputs/model_cosine_difference_correlations_20260923/inputs/llama31_70b_{persona}_axes.npz'
                receipt=read(PROJECT/'outputs/model_cosine_difference_correlations_20260923/completion_status.json')
                assert sha(p)==receipt['output_sha256'][str(p.relative_to(PROJECT))]
            z=np.load(p);assert list(z['layers'])==layers and list(z['names'])==d['axis_names']
            raw.append(z['raw'][take]);sources[str(p)]=sha(p)
        else:
            bank=Path(d['axis_source']['banks'][persona]['path'])
            assert sha(bank)==d['axis_source']['banks'][persona]['sha256']
            sources[str(bank)]=sha(bank)
            axes=read(prior/'axes.json');axes=axes.get('axes',axes) if isinstance(axes,dict) else axes
            with h5py.File(bank,'r') as f:
                assert list(f['__layer_indices__'][:])==layers and f.attrs['complete']
                a=np.stack([np.stack([np.stack([f[p.replace('/','_')][li]-f[n.replace('/','_')][li] for p,n in axis['pairs']]).mean(0) for axis in axes]) for li in take])
            raw.append(a)
    raw=np.array(raw,dtype=np.float32)
    saved=np.load(prior/'geometry.npz');old_personas=list(saved['personas']) if 'personas' in saved else d['personas']
    for pi,p in enumerate(PERSONAS):np.testing.assert_array_equal(raw[pi,2],saved['raw'][old_personas.index(p)])
    canonical=raw*np.array(d['axis_signs'],dtype=np.float32)[None,None,:,None]
    units=canonical.astype(float)/np.linalg.norm(canonical.astype(float),axis=-1,keepdims=True)
    geometry=units@units.swapaxes(-1,-2)
    for pi,p in enumerate(PERSONAS):
        np.testing.assert_allclose(geometry[pi,2],saved['geometry'][old_personas.index(p)],atol=3e-7,rtol=0)
        geometry[pi,2]=saved['geometry'][old_personas.index(p)]
    assert raw.shape[:3]==(2,3,33) and np.isfinite(raw).all()
    np.savez_compressed(out/'axes.npz',raw=raw,geometry=geometry,layers=np.array(layers)[take],personas=PERSONAS,names=d['axis_names'])
    atomic_json(out/'prepared.json',dict(status='complete',axes_sha256=sha(out/'axes.npz'),source_hashes=sources,layers=np.array(layers)[take].tolist(),focal_raw_exact=True))
    print('PREPARED',tag,flush=True)

def load(tag):
    import torch,transformers
    from fast_spillover_cached import prepare_vocabulary_head
    old,prior,out=paths(tag);receipt=read(out/'prepared.json')
    assert receipt['status']=='complete' and sha(out/'axes.npz')==receipt['axes_sha256']
    for p,h in receipt['source_hashes'].items():
        if not p.endswith('.h5'):assert sha(p)==h,p
    d=read(prior/'design.json');tok=transformers.AutoTokenizer.from_pretrained(d['model'],revision=d['revision'],local_files_only=True);tok.pad_token=tok.eos_token
    kwargs=dict(torch_dtype=torch.bfloat16,attn_implementation='sdpa',device_map='auto')
    # Device placement uses the visible GPUs and the model's native loader.
    model=getattr(transformers,d['model_class']).from_pretrained(d['model'],revision=d['revision'],local_files_only=True,**kwargs).eval()
    assert model.config._commit_hash==d['revision'] and all(p.device.type=='cuda' for p in model.parameters())
    head=prepare_vocabulary_head(model)
    return old,prior,out,d,tok,model,np.load(out/'axes.npz'),head

def score(model,tok,axes,d,persona,word):
    from fast_spillover_cached import score_cached,_pending
    _pending.clear()
    result=[score_cached(model,tok,axes,d,persona,word,r) for r in range(33)]
    logs=np.concatenate([r['logs'] for r in result])
    margins=np.logaddexp(logs[:,0],logs[:,1])-np.logaddexp(logs[:,2],logs[:,3])
    grid=margins.reshape(33,67);signs=np.array(d['axis_signs'])
    effects=(grid[:,1::2]-grid[:,2::2]).T/2*signs[:,None]*signs[None,:]
    mass=np.concatenate([r['mass'] for r in result])
    assert np.isfinite(logs).all() and np.isfinite(effects).all() and mass.max()<=1.0001
    return dict(logs=logs,margins=margins,effects=effects,mass=mass),result

def smoke(tag):
    import torch
    from collect import score_group
    old,prior,out,d,tok,model,z,head=load(tag)
    word=read(prior/'sample.json')[2]['term'];checks=[];cached=[];direct=[]
    for li,layer in enumerate(z['layers']):
        d['layer']=int(layer);cs=[];ds=[]
        for pi,persona in enumerate(PERSONAS):
            raw=z['raw'][pi,li];axes=torch.tensor(raw/np.linalg.norm(raw,axis=-1,keepdims=True),device='cuda:0')
            start=time.monotonic();arrays,res=score(model,tok,axes,d,persona,word)
            seconds=time.monotonic()-start;a=[];b=[]
            for rating in [0,7,32]:
                ref=score_group(model,tok,axes,d,persona,word,rating,verify=False)
                x=res[rating]['margins'];y=ref['margins'];a.extend((x[1::2]-x[2::2])/2);b.extend((y[1::2]-y[2::2])/2)
            a=np.array(a);b=np.array(b);r=float(np.corrcoef(a,b)[0,1]);rel=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12));rmse=float(np.sqrt(np.mean((a-b)**2)))
            # Same relative parity thresholds as prior run, with a declared
            # absolute-error alternative for near-zero intervention responses.
            passed=(r>=.99 and rel<=.10) or rmse<=.01
            checks.append(dict(layer=int(layer),persona=persona,r=r,relative_rmse=rel,rmse=rmse,passed=bool(passed),seconds_per_word_persona=seconds));cs.append(a);ds.append(b)
            print('SMOKE',tag,layer,persona,checks[-1],flush=True)
        a=cs[0]-cs[1];b=ds[0]-ds[1]
        mask=np.ones((3,33),bool)
        for i,j in enumerate([0,7,32]):mask[i,j]=False
        a=a.reshape(3,33)[mask];b=b.reshape(3,33)[mask]
        r=float(np.corrcoef(a,b)[0,1]);rel=float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-12));rmse=float(np.sqrt(np.mean((a-b)**2)))
        checks.append(dict(layer=int(layer),persona='difference',r=r,relative_rmse=rel,rmse=rmse,passed=bool((r>=.98 and rel<=.15) or rmse<=.015)))
    passed=all(c['passed'] for c in checks)
    atomic_json(out/'smoke.json',dict(status='passed' if passed else 'failed',checks=checks,axes_sha256=sha(out/'axes.npz'),code_manifest_sha256=sha(ROOT/'frozen.json'),head=head,gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]))
    assert passed,'Technical parity failed; no production'

def collect(tag,li,split):
    import torch
    old,prior,out,d,tok,model,z,head=load(tag)
    gate=read(out/'smoke.json');assert gate['status']=='passed' and gate['axes_sha256']==sha(out/'axes.npz') and gate['code_manifest_sha256']==sha(ROOT/'frozen.json')
    assert li in [0,1,2] and 0<=split<8
    d['layer']=int(z['layers'][li]);sample=read(prior/'sample.json')
    indices=read(old/'selection.json')['evaluation_indices'][split::8]
    folder=out/f'layer_{d["layer"]:02d}';folder.mkdir(exist_ok=True)
    import hashlib
    signature=hashlib.sha256((sha(ROOT/'frozen.json')+sha(out/'axes.npz')+str(d['layer'])+sha(old/'selection.json')).encode()).hexdigest()
    records=[];started=time.monotonic()
    for wi in indices:
        for pi,persona in enumerate(PERSONAS):
            path=folder/f'{wi:05d}_{persona}.npz';meta=path.with_suffix('.json')
            if path.exists() and meta.exists():
                m=read(meta);assert m['signature']==signature and m['npz_sha256']==sha(path);records.append(m);continue
            raw=z['raw'][pi,li];axes=torch.tensor(raw/np.linalg.norm(raw,axis=-1,keepdims=True),device='cuda:0')
            start=time.monotonic();arrays,_=score(model,tok,axes,d,persona,sample[wi]['term'])
            temp=path.with_suffix('.partial.npz');np.savez_compressed(temp,**arrays,word_index=wi,word=sample[wi]['term'],signature=signature);temp.replace(path)
            m=dict(word_index=wi,word=sample[wi]['term'],persona=persona,layer=d['layer'],signature=signature,npz_sha256=sha(path),seconds=time.monotonic()-start)
            atomic_json(meta,m);records.append(m);print('WORD_COMPLETE',tag,d['layer'],wi,persona,round(m['seconds'],2),flush=True)
    atomic_json(folder/f'manifest_{split:03d}.json',dict(status='complete',indices=indices,records=records,signature=signature,seconds=time.monotonic()-started,job_id=os.environ.get('SLURM_JOB_ID')))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase');p.add_argument('tag');p.add_argument('--layer-index',type=int);p.add_argument('--split',type=int);a=p.parse_args();check_code()
    if a.phase=='prepare':prepare(a.tag)
    elif a.phase=='smoke':smoke(a.tag)
    elif a.phase=='collect':collect(a.tag,a.layer_index,a.split)
    else:raise ValueError(a.phase)
