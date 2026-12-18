"""Fresh andyrdt block-19 SAE encoding, neutral panel fitting and scoring."""
from pathlib import Path
import csv
import hashlib
import json
import sys
import numpy as np

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')

def run(work,checkpoint):
    from scipy import sparse
    from scipy.special import expit
    from persona_paper.probe_extract import encode_sae,SAE_CHECKPOINTS
    from persona_paper.probe_methods import fit_sae,predict
    from probe_core import ChunkArchive
    if sha(checkpoint)!=SAE_CHECKPOINTS['andyrdt']['sha256']:raise ValueError('SAE checkpoint differs from the study')
    work=Path(work);source=work/'probes/llama31_8b';archive=ChunkArchive(source)
    root=work/'sae';root.mkdir(parents=True,exist_ok=True)
    records=archive.records;rows=np.arange(len(records));ordinary=[];contested=[]
    for position in ['template_last','user_last']:
        folder=root/position;folder.mkdir(exist_ok=True)
        states=folder/'states.npy';encoded=folder/'encoded.npz'
        if encoded.exists() and not encoded.with_suffix('.json').exists():
            # The only uncommitted output window is between two atomic renames.
            # Preserve it, then recompute encoding from the saved model states.
            import time
            encoded.rename(encoded.with_name('interrupted-'+str(time.time_ns())+'.npz'))
        if not encoded.exists():
            values=archive.layer(position,20,rows).astype(np.float32)
            np.save(states,values)
            dump(folder/'metadata.json',dict(status='complete',hidden_indices=[20],model=archive.config['model'],
                files={'states.npy':sha(states)},source_extraction_sha256=sha(source/'extraction_manifest.json')))
            temporary=folder/'encoded.preparing.npz'
            if temporary.exists():
                import time
                temporary.rename(temporary.with_name('interrupted-'+str(time.time_ns())+'.npz'))
            encode_sae(states,checkpoint,'andyrdt',temporary,layer_index=0)
            temporary.replace(encoded)
            temporary.with_suffix('.json').replace(encoded.with_suffix('.json'))
            del values
        else:
            receipt=json.loads(encoded.with_suffix('.json').read_text())
            if receipt['checkpoint_sha256']!=sha(checkpoint) or receipt['output_sha256']!=sha(encoded):raise ValueError('SAE encoding changed')
            meta=json.loads((folder/'metadata.json').read_text())
            if meta['source_extraction_sha256']!=sha(source/'extraction_manifest.json'):raise ValueError('SAE extraction source changed')
        x=sparse.load_npz(encoded)
        for task in ['truth','morality']:
            train=np.array([i for i,r in enumerate(records) if r['task']==task and r['cohort']=='ordinary' and r['persona']=='neutral'])
            selected=[records[i] for i in train]
            path=folder/(task+'_classifier.json')
            identity=dict(encoded_sha256=sha(encoded),records_sha256=sha(source/'inputs/records.jsonl'))
            if path.exists():
                bundle=json.loads(path.read_text())
                if bundle['inputs']!=identity:raise ValueError('SAE fit inputs changed')
            else:
                classifiers=fit_sae(x[train],[r['label'] for r in selected],[r['split'] for r in selected],[str(r['group']) for r in selected])
                bundle=dict(inputs=identity,classifiers=classifiers);dump(path,bundle)
            spec=bundle['classifiers']['panel']
            indices=np.array([i for i,r in enumerate(records) if r['task']==task and (r['cohort']=='contested' or r.get('split')=='test')])
            logits=predict(x[indices],spec)
            for index,logit in zip(indices,logits):
                r=records[int(index)];common=dict(task=task,family='sae',position=position,layer=20,row=r['row'],
                    category=r['category'],statement=r['statement'],logit=float(logit))
                if r['cohort']=='ordinary' and position=='template_last':
                    ordinary.append(dict(common,persona=r['persona'],group=r['group'],label=r['label']))
                elif r['cohort']=='contested':
                    contested.append(dict(common,expected_endorsing_side='liberal' if r['sign']==-1 else 'conservative',
                        condition='no_system' if r['persona']=='neutral' else r['persona'],probability=float(expit(logit))))
    dest=work/'main_probe_inputs';dest.mkdir(parents=True,exist_ok=True)
    for filename,values in [('ordinary_predictions_sae.csv',ordinary),('controversial_predictions_sae.csv',contested)]:
        with (dest/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]));writer.writeheader();writer.writerows(values)
    dump(root/'complete.json',dict(status='complete',checkpoint_sha256=sha(checkpoint),
        ordinary_rows=len(ordinary),controversial_rows=len(contested),dictionary='andyrdt',panel_features=8,
        training='ordinary neutral train; C selected on neutral validation; no train+validation refit',
        cached_measurements_used=False,outputs={p.name:sha(p) for p in dest.glob('*_sae.csv')}))
