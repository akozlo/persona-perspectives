"""Reconstruct every saved steering effect before creating plot input arrays."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def corr(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float)
    x=x-x.mean();y=y-y.mean();den=np.linalg.norm(x)*np.linalg.norm(y)
    if den==0:raise ValueError('Constant steering/geometry endpoint')
    return float(x@y/den)

def analyze(root,tag,top_path):
    root=Path(root);out=root/'steering'/tag
    for name,digest in read(root/'frozen.json').items():
        if sha(root/name)!=digest:raise ValueError('Frozen steering source changed: '+name)
    z=np.load(out/'axes.npz');prep=read(out/'prepared.json')
    if sha(out/'axes.npz')!=prep['axes_sha256']:raise ValueError('Steering axes changed')
    selection=read(root/'selection.json');indices=selection['evaluation_indices']
    design=read(root/'inputs/models'/tag/'design.json');sample=read(root/'inputs/models'/tag/'sample.json')
    if len(indices)!=1000 or set(indices)&set(selection['pilot_indices']):raise ValueError('Invalid evaluation sample')
    signs=np.asarray(design['axis_signs']);sources={};effects=[]
    for layer in z['layers']:
        folder=out/f'layer_{int(layer):02d}'
        manifests=[read(folder/f'manifest_{i:03d}.json') for i in range(8)]
        if any(m['status']!='complete' for m in manifests) or sorted(sum([m['indices'] for m in manifests],[]))!=indices:
            raise ValueError('Incomplete or duplicate steering shards')
        signatures={m['signature'] for m in manifests}
        if len(signatures)!=1:raise ValueError('Mixed steering signatures')
        current=[]
        for index in indices:
            pair=[]
            for persona in ['liberal','conservative']:
                path=folder/f'{index:05d}_{persona}.npz';receipt=read(path.with_suffix('.json'))
                if receipt['npz_sha256']!=sha(path) or receipt['signature'] not in signatures:raise ValueError('Steering checkpoint mismatch')
                a=np.load(path)
                if int(a['word_index'])!=index or str(a['word'])!=sample[index]['term']:raise ValueError('Steering word alignment mismatch')
                logs=a['logs'];m=np.logaddexp(logs[:,0],logs[:,1])-np.logaddexp(logs[:,2],logs[:,3])
                np.testing.assert_allclose(m,a['margins'],rtol=0,atol=1e-12)
                grid=m.reshape(33,67);effect=(grid[:,1::2]-grid[:,2::2]).T/2*signs[:,None]*signs[None,:]
                np.testing.assert_allclose(effect,a['effects'],rtol=0,atol=1e-12)
                np.testing.assert_allclose(np.exp(logs).sum(1),a['mass'],rtol=0,atol=2e-12)
                if not np.isfinite(effect).all() or np.max(a['mass'])>1.0001:raise ValueError('Invalid candidate probabilities')
                sources[str(path.relative_to(root))]=sha(path);pair.append(effect)
            current.append(pair)
        effects.append(current)
    effects=np.asarray(effects);terms=[sample[i]['term'] for i in indices]
    arrays=dict(effects=effects,geometry=z['geometry'],helpful_geometry=z['helpful_geometry'],layers=z['layers'],terms=terms,indices=indices)
    np.savez_compressed(out/'effects.npz',**arrays)
    # Public adapter location; same data, no independent computation.
    np.savez_compressed(root/'effects.npz',**arrays)
    top=set(read(top_path));a,b=np.indices((33,33))
    masks={'all33':a!=b,'without_political':(a!=b)&(a!=0)&(b!=0),
           'original_top10':(a!=b)&(np.isin(a,list(top))|np.isin(b,list(top)))}
    if masks['original_top10'].sum()!=550:raise ValueError('Historical edge mask changed')
    summary=[];edges=[];levels=[]
    counts=np.random.default_rng(2026092501).multinomial(1000,np.full(1000,.001),size=999)/1000
    for li,layer in enumerate(z['layers']):
        mean=effects[li].mean(0);geometry=z['geometry'][:,li]
        for view,mask in masks.items():
            x=(geometry[0]-geometry[1])[mask];y=(mean[0]-mean[1])[mask]
            draw=counts@(effects[li,:,0]-effects[li,:,1])[:,mask]
            boot=[corr(x,v) for v in draw];lo,hi=np.quantile(boot,[.025,.975])
            summary.append(dict(model=tag,layer=int(layer),view=view,words=1000,directed_pairs=int(mask.sum()),
                delta_r=corr(x,y),ci_low=lo,ci_high=hi))
            for aa,bb in zip(*np.where(mask)):
                edges.append(dict(model=tag,layer=int(layer),view=view,steering_axis=design['axis_names'][aa],
                    rating_axis=design['axis_names'][bb],delta_cosine=float(geometry[0,aa,bb]-geometry[1,aa,bb]),
                    delta_spillover=float(mean[0,aa,bb]-mean[1,aa,bb])))
            for pi,persona in enumerate(['liberal','conservative']):
                for name,g in [('opposite',geometry[1-pi]),('helpful',z['helpful_geometry'][li]),('matched',geometry[pi])]:
                    levels.append(dict(model=tag,layer=int(layer),view=view,persona=persona,geometry=name,pearson=corr(g[mask],mean[pi][mask])))
    for name,rows in [('summary',summary),('edges',edges),('levels',levels)]:pd.DataFrame(rows).to_csv(root/(name+'.csv'),index=False)
    receipt=dict(status='complete',checkpoints=len(sources),source_sha256=sources,cached_measurements_used=False,
                 effects_sha256=sha(root/'effects.npz'),axes_sha256=sha(out/'axes.npz'),
                 words=1000,cohort=root.parent.name,model=tag)
    (root/'analysis_complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
