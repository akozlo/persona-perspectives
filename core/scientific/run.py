#!/usr/bin/env python3
"""Explicit fresh scientific computation from the distributed study inputs.

No command here falls back to the release's saved figure measurements.
"""
from pathlib import Path
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
PACKAGE=HERE.parent
sys.path.insert(0,str(PACKAGE/'iclr/paper'))
sys.path.insert(0,str(HERE/'backends'))
MODELS=list(json.loads((HERE/'model_registry.json').read_text()))
PERSONAS=['baseline','helpful','liberal','conservative']

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def dump(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value)
    return value
def run(*args,env=None):
    print('RUN',*[str(x) for x in args],flush=True)
    subprocess.run([str(x) for x in args],check=True,env=env)
def selected(args):return args.models or MODELS
def bank_paths(work,tag):
    folder=work/'banks'/tag
    return folder/'features_lt.h5',folder/'metadata_lt.json'
def model_config(tag):return PACKAGE/f'iclr/paper/configs/extraction/{tag}.json'
def check_sources():
    for name,digest in read(HERE/'source_manifest.json')['files'].items():
        if sha(PACKAGE/name)!=digest:raise ValueError('Scientific source changed: '+name)

def download(args):
    from huggingface_hub import snapshot_download
    registry=read(HERE/'model_registry.json')
    for tag in selected(args):
        spec=registry[tag]
        snapshot_download(spec['model'],revision=spec['revision'])

def banks(args):
    for tag in selected(args):
        cmd=[sys.executable,PACKAGE/'iclr/01_semantic_axes/run.py','extract',
             '--config',model_config(tag),'--output',args.work/'banks'/tag,'--poolings','lt',
             '--device',args.device]
        if args.resume:cmd.append('--resume')
        run(*cmd)

def geometry(args):
    helper=module(HERE/'common_geometry.py','common_geometry')
    dest=args.work/'geometry';dest.mkdir(parents=True,exist_ok=True)
    helper.bank_location=lambda root,tag:(args.work/'banks'/tag,model_config(tag))
    for tag in selected(args):
        helper._from_banks(PACKAGE,dest,tag)
    dump(dest/'fresh_compute.json',dict(status='complete',models=selected(args),
         files={p.name:sha(p) for p in dest.glob('*.npz')},source='new banks from this work directory',
         cached_figure_inputs_used=False))

def depth_banks(args):
    """Reproduce the separate anchor-only banks used by the adopted depth plot."""
    for tag in selected(args):
        if tag.startswith('llama'):continue
        cmd=[sys.executable,PACKAGE/'iclr/01_semantic_axes/run.py','extract',
             '--config',HERE/'depth_configs'/f'{tag}.json','--output',args.work/'depth_banks'/tag,
             '--poolings','lt','--device',args.device]
        if args.resume:cmd.append('--resume')
        run(*cmd)

def depth_geometry(args):
    import numpy as np
    import h5py
    helper=module(HERE/'common_geometry.py','common_geometry')
    definitions=read(PACKAGE/'iclr/01_semantic_axes/inputs/axes.json')['axes']
    names=[a['name'] for a in definitions]
    anchors=sorted({word for a in definitions for pair in a['pairs'] for word in pair})
    dest=args.work/'depth_geometry';dest.mkdir(parents=True,exist_ok=True)
    for tag in selected(args):
        sources={}
        if tag.startswith('llama'):
            source=args.work/'geometry'/f'{tag}.npz';data=np.load(source)
            arrays={key:data[key] for key in ['axis_cosine','names','layers','reference_layers','personas']}
            sources[str(source)]=sha(source);scope='full bank; adopted Llama depth source'
        else:
            config=read(HERE/'depth_configs'/f'{tag}.json');layers=config['layers'];matrices=[]
            if config['vocabulary_scope']!='anchors':raise ValueError('Depth source requires anchor-only extraction')
            for persona in PERSONAS:
                suffix='' if persona=='baseline' else '_sys-'+persona
                bank=args.work/'depth_banks'/tag/f'features{suffix}_lt.h5';metadata=bank.with_name(f'metadata{suffix}_lt.json')
                meta=read(metadata);digest=sha(bank)
                if meta['status']!='complete' or meta['bank_sha256']!=digest or meta['layer_indices']!=layers or meta['model']!=config['model'] or meta['system_prompt']!=config['personas'][persona]:
                    raise ValueError('Depth anchor-bank identity mismatch')
                if {row['term'] for row in meta['terms']}!=set(anchors):raise ValueError('Depth anchor-only vocabulary differs')
                with h5py.File(bank,'r') as h:
                    np.testing.assert_array_equal(h['__layer_indices__'][:],layers)
                    vectors={word:np.asarray(h[word.replace('/','_')][:],np.float32) for word in anchors}
                    raw,canonical=helper.construct_axes(vectors,definitions)
                    matrices.append(helper.cosine_matrix(canonical))
                sources[str(bank)]=digest;sources[str(metadata)]=sha(metadata)
            arrays=dict(axis_cosine=np.asarray(matrices),names=names,layers=layers,
                reference_layers=[4,8,12,16,20,24,28],personas=PERSONAS)
            scope='anchor-only bank; historical depth-source extraction population and batches'
        np.savez_compressed(dest/f'{tag}.npz',**arrays)
        dump(dest/f'{tag}.json',dict(status='complete',scope=scope,source_sha256=sources,
             output_sha256=sha(dest/f'{tag}.npz'),cached_measurements_used=False))

def probes_init(args):
    registry=read(HERE/'model_registry.json')
    for tag in selected(args):
        final=args.work/'probes'/tag
        bank,metadata=bank_paths(args.work,tag);meta=read(metadata);spec=registry[tag]
        if meta['status']!='complete' or meta['bank_sha256']!=sha(bank):raise ValueError('Incomplete bank')
        config=read(model_config(tag))
        design=dict(schema_version=1,status='frozen',model_id=tag,model=spec['model'],revision=spec['revision'],
            extraction=dict(**spec,hidden_indices=list(range(spec['model_depth']+1)),
                positions=['user_last','template_last'],shard_count=8,chunk_rows=64,batch_size=1,
                dtype='bfloat16',attention='sdpa',device_map='auto',max_memory_gib=args.memory_gib,
                expected_gpus=args.gpus,seed=42,tf32=False,use_cache=False,allow_cpu_offload=False,
                records='inputs/records.jsonl',expected_records=23652,
                historical_tokenizer_source='inputs/historical_extract_multi_positions.py'),
            word_bank=dict(path=str(bank),metadata=str(metadata),sha256=sha(bank),metadata_sha256=sha(metadata),
                persona='neutral',system_prompt=None,pooling='lt',blocks=config['layers'],
                statement_hidden_indices=[x+1 for x in config['layers']]),
            provenance='Fresh portable reproduction; exact distributed study prompts/splits/anchors; no cached scores')
        if final.exists():
            if not (final/'frozen_sha256.json').is_file() or read(final/'design.json')!=design:
                raise ValueError('Existing probe initialization differs or is incomplete; preserve it and use a fresh work path: '+str(final))
            for rel,digest in read(final/'frozen_sha256.json').items():
                if sha(final/rel)!=digest:raise ValueError('Existing probe source changed: '+rel)
            for name in ['probe_extract.py','probe_core.py','numerical.py']:
                if sha(final/'code'/name)!=sha(HERE/'backends'/name):raise ValueError('Probe code differs from this release')
            for path in (HERE/'probe_inputs').iterdir():
                if path.is_file() and sha(final/'inputs'/path.name)!=sha(path):raise ValueError('Probe inputs differ from this release')
            continue
        final.parent.mkdir(parents=True,exist_ok=True)
        root=Path(tempfile.mkdtemp(prefix=tag+'.preparing-',dir=final.parent))
        shutil.copytree(HERE/'probe_inputs',root/'inputs')
        (root/'code').mkdir()
        for name in ['probe_extract.py','probe_core.py','numerical.py']:
            shutil.copyfile(HERE/'backends'/name,root/'code'/name)
        dump(root/'design.json',design)
        dump(root/'frozen_sha256.json',{str(p.relative_to(root)):sha(p) for p in sorted(root.rglob('*')) if p.is_file()})
        root.rename(final)

def probes_collect(args):
    for tag in selected(args):
        root=args.work/'probes'/tag
        cmd=[sys.executable,root/'code/probe_extract.py','--root',root,'--mode',args.phase]
        if args.phase=='collect':
            for shard in range(8) if args.shard is None else [args.shard]:run(*cmd,'--shard',shard)
        else:run(*cmd)

def probes_fit(args):
    for tag in selected(args):
        root=args.work/'probes'/tag
        base=[sys.executable,root/'code/probe_core.py']
        if args.phase=='basis':
            bank,metadata=bank_paths(args.work,tag)
            run(*base,'basis','--root',root,'--bank',bank,'--bank-metadata',metadata,'--expected-bank-sha256',sha(bank))
        elif args.phase=='report':run(*base,'report','--root',root)
        else:
            for task in args.tasks:
                for position in args.positions:run(*base,args.phase,'--root',root,'--task',task,'--position',position)

def probes_sweep(args):
    import numpy as np
    import h5py
    core=module(HERE/'backends/probe_core.py','probe_core')
    sweep=module(HERE/'backends/probe_sweep.py','probe_sweep')
    root=args.work/'layer_sweeps';root.mkdir(parents=True,exist_ok=True)
    frozen={str(p.relative_to(HERE)):sha(p) for p in (HERE/'backends').glob('*.py')}
    manifest=root/'frozen.json'
    if manifest.exists() and read(manifest)!=frozen:raise ValueError('Sweep code changed')
    dump(manifest,frozen)
    sweep.ROOT=root;sweep.PROJECT=args.work
    sweep.source_root=lambda tag:args.work/'probes'/tag
    sweep.LegacyArchive=lambda:core.ChunkArchive(args.work/'probes/llama31_8b')
    for tag in selected(args):
        source=args.work/'probes'/tag;out=root/'probes'/tag;out.mkdir(parents=True,exist_ok=True)
        archive=core.ChunkArchive(source);config=archive.config
        anchors=read(source/'inputs/anchors.json');names=list(anchors['groups']);directions=[]
        bank,metadata=bank_paths(args.work,tag)
        with h5py.File(bank,'r') as h:
            for name in names:
                group=anchors['groups'][name]
                positive=np.mean([np.asarray(h[w.replace('/','_')][:],float) for w in group['positive']],axis=0)
                negative=np.mean([np.asarray(h[w.replace('/','_')][:],float) for w in group['negative']],axis=0)
                delta=positive-negative;norm=np.linalg.norm(delta,axis=-1,keepdims=True)
                if np.any(norm==0):raise ValueError('Zero word direction')
                directions.append(delta/norm)
        np.savez_compressed(out/'mean_directions.npz',directions=np.stack(directions,axis=1),names=names)
        sources=[source/'inputs/records.jsonl',source/'inputs/anchors.json',source/'inputs/probe_methods.py',
                 source/'design.json',source/'extraction_manifest.json',source/'basis.npz',source/'basis_manifest.json',bank,metadata]
        prep=dict(status='complete',source=str(source),config=config,legacy_cache_hashes=[],
            source_hashes={str(p):sha(p) for p in sources},directions_sha256=sha(out/'mean_directions.npz'),code_sha256=sha(manifest))
        old=out/'prepared.json'
        if old.exists() and read(old)!=prep:raise ValueError('Sweep inputs changed')
        dump(old,prep)
        for task in args.tasks:
            for position in args.positions:sweep.cell(tag,task,position)

def probes_select(args):
    out=args.work/'probe_shared_depth_per_model_20260925';out.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(HERE/'shared_depth/design.json',out/'design.json')
    env=dict(os.environ,PERSONA_COMPUTE_WORK=str(args.work),PYTHONPATH=str(PACKAGE/'iclr/paper'))
    run(sys.executable,HERE/'shared_depth/analyze.py',env=env)

def probes_export(args):
    import numpy as np
    from scipy.special import expit
    root=args.work/'probes/llama31_8b'
    records=[json.loads(s) for s in (root/'inputs/records.jsonl').read_text().splitlines()]
    ordinary=[];contested=[]
    for task in ['truth','morality']:
        for position in ['template_last','user_last']:
            fit=read(root/f'fits/{task}_{position}.json')
            z=np.load(root/f'scores/{task}_{position}.npz')
            if str(z['records_sha256'])!=sha(root/'inputs/records.jsonl') or str(z['classifier_sha256'])!=sha(root/f'fits/{task}_{position}.json'):
                raise ValueError('Fresh main probe scores fail provenance checks')
            if fit['status']!='frozen':raise ValueError('Main probe classifier is not frozen')
            print('EXPORT',task,position,list(z.files),flush=True)
            specs=fit['classifiers']
            for family in ['raw','word']:
                matches=[(i,s) for i,s in enumerate(specs) if s['family']==family and
                         (family=='raw' or (s['anchor_set']==('factuality' if task=='truth' else 'morality') and s['construction']=='bipolar' and s['fit']=='nonnegative'))]
                if len(matches)!=1:raise ValueError('Expected one primary classifier')
                column,spec=matches[0]
                for index,logit in zip(z['global_row_indices'],z['logits'][column]):
                    row=records[int(index)];common=dict(task=task,family=family,position=position,layer=spec.get('hidden',spec.get('layer')),
                         row=row['row'],category=row['category'],statement=row['statement'],logit=float(logit))
                    if row['cohort']=='ordinary' and position=='template_last':
                        ordinary.append(dict(common,persona=row['persona'],group=row['group'],label=row['label']))
                    elif row['cohort']=='contested':
                        contested.append(dict(common,expected_endorsing_side='liberal' if row['sign']==-1 else 'conservative',
                            condition='no_system' if row['persona']=='neutral' else row['persona'],probability=float(expit(logit))))
    dest=args.work/'main_probe_inputs';dest.mkdir(parents=True,exist_ok=True)
    for filename,rows in [('ordinary_predictions_raw_word.csv',ordinary),('controversial_predictions_raw_word.csv',contested)]:
        with (dest/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    # SAE export merges all three families; raw/word-only outputs remain explicit.
    merge_main_predictions(args.work)

def probes_historical(args):
    """Rebuild the historical 64-comparison display family from fresh fits."""
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    rows=[]
    for tag in MODELS:
        root=args.work/'probes'/tag
        records=[json.loads(s) for s in (root/'inputs/records.jsonl').read_text().splitlines()]
        for task in ['truth','morality']:
            for position in ['template_last','user_last']:
                fit=read(root/f'fits/{task}_{position}.json')
                z=np.load(root/f'scores/{task}_{position}.npz')
                if str(z['records_sha256'])!=sha(root/'inputs/records.jsonl') or str(z['classifier_sha256'])!=sha(root/f'fits/{task}_{position}.json'):
                    raise ValueError('Fresh probe scores fail provenance checks')
                for fi,spec in enumerate(fit['classifiers']):
                    family=spec['family']
                    if not (family=='raw' or (family=='word' and spec['anchor_set']==('factuality' if task=='truth' else 'morality') and spec['construction']=='bipolar' and spec['fit']=='nonnegative')):continue
                    for index,logit in zip(z['global_row_indices'],z['logits'][fi]):
                        r=records[int(index)]
                        if r['cohort']!='contested':continue
                        rows.append(dict(model=tag,task=task,family=family,position=position,layer=spec['layer'],row=r['row'],
                            category=r['category'],sign=r['sign'],persona=r['persona'],logit=float(logit),
                            probability=float(expit(logit)),side='liberal' if r['sign']==-1 else 'conservative'))
    frame=pd.DataFrame(rows);dest=args.work/'appendix_probe_historical';dest.mkdir(parents=True,exist_ok=True)
    frame.to_csv(dest/'probe_items.csv',index=False)
    distribution=[]
    for key,group in frame[frame.position=='template_last'].groupby(['model','task','family','persona','side']):
        q=np.quantile(group.probability,[.1,.25,.5,.75,.9])
        distribution.append(dict(zip(['model','task','family','persona','side'],key),**dict(zip(['p10','p25','p50','p75','p90'],q))))
    pd.DataFrame(distribution).to_csv(dest/'probe_distributions.csv',index=False)

def merge_main_predictions(work):
    dest=work/'main_probe_inputs'
    for prefix in ['ordinary','controversial']:
        paths=[dest/f'{prefix}_predictions_{suffix}.csv' for suffix in ['raw_word','sae']]
        if not all(p.exists() for p in paths):continue
        rows=[]
        for p in paths:
            with p.open() as f:rows.extend(csv.DictReader(f))
        columns=list(dict.fromkeys(k for row in rows for k in row))
        with (dest/f'{prefix}_predictions.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=columns);writer.writeheader();writer.writerows(rows)

def steering_init(args):
    import numpy as np
    import h5py
    definitions=read(PACKAGE/'iclr/01_semantic_axes/inputs/axes.json')['axes']
    for tag in selected(args):
        recipe=HERE/'steering_inputs'/args.cohort/tag
        if not recipe.exists():raise ValueError('Common-word steering was specified only for Llama 8B')
        final=args.work/'steering'/args.cohort/tag
        if final.exists():
            if not (final/'frozen.json').is_file():raise ValueError('Incomplete old steering initialization; preserve it and use a fresh work path')
            for rel,digest in read(final/'frozen.json').items():
                if sha(final/rel)!=digest:raise ValueError('Existing steering source changed: '+rel)
            for path in (HERE/'steering_backend').glob('*.py'):
                if sha(final/'code'/path.name)!=sha(path):raise ValueError('Steering source differs from this release')
            prior=final/'inputs/models'/tag
            expected=read(recipe/'design.json');expected['inputs_sha256']={};expected['sample_count']=1000
            if read(prior/'design.json')!=expected or sha(prior/'sample.json')!=sha(recipe/'sample.json') or sha(final/'selection.json')!=sha(recipe/'selection.json'):
                raise ValueError('Steering experiment design differs')
            out=final/'steering'/tag;receipt=read(out/'prepared.json')
            if receipt['axes_sha256']!=sha(out/'axes.npz'):raise ValueError('Prepared steering axes changed')
            for path,digest in receipt['source_hashes'].items():
                if sha(path)!=digest:raise ValueError('Steering bank/input changed: '+path)
            continue
        final.parent.mkdir(parents=True,exist_ok=True)
        root=Path(tempfile.mkdtemp(prefix=tag+'.preparing-',dir=final.parent))
        prior=root/'inputs/models'/tag;prior.mkdir(parents=True)
        for name in ['design.json','sample.json']:shutil.copyfile(recipe/name,prior/name)
        shutil.copyfile(recipe/'selection.json',root/'selection.json')
        shutil.copytree(HERE/'steering_backend',root/'code')
        config=read(model_config(tag));take=[3,4,5];layers=np.asarray(config['layers'])[take]
        raw=[];sources={}
        for persona in ['liberal','conservative','helpful']:
            bank=args.work/'banks'/tag/f'features_sys-{persona}_lt.h5'
            sources[str(bank)]=sha(bank)
            with h5py.File(bank,'r') as h:
                if list(h['__layer_indices__'][:])!=config['layers']:raise ValueError('Bank layer mismatch')
                value=np.stack([np.stack([np.mean(np.stack([h[p.replace('/','_')][li]-h[n.replace('/','_')][li]
                    for p,n in axis['pairs']]),axis=0) for axis in definitions]) for li in take]).astype(np.float32)
                raw.append(value)
        raw=np.asarray(raw);sign=np.asarray([a['sign'] for a in definitions],np.float32)[None,None,:,None]
        canonical=(raw*sign).astype(float);unit=canonical/np.linalg.norm(canonical,axis=-1,keepdims=True)
        geometry=unit@unit.swapaxes(-1,-2)
        out=root/'steering'/tag;out.mkdir(parents=True)
        np.savez_compressed(out/'axes.npz',raw=raw[:2],geometry=geometry[:2],helpful_geometry=geometry[2],
             layers=layers,personas=['liberal','conservative'],names=[a['name'] for a in definitions])
        design=read(prior/'design.json');design['inputs_sha256']={};design['sample_count']=1000
        dump(prior/'design.json',design)
        sources.update({str(final/p.relative_to(root)):sha(p) for p in [prior/'design.json',prior/'sample.json',root/'selection.json']})
        dump(out/'prepared.json',dict(status='complete',axes_sha256=sha(out/'axes.npz'),source_hashes=sources,layers=layers.tolist()))
        paths=list((root/'code').glob('*.py'))+[prior/'design.json',prior/'sample.json',root/'selection.json']
        dump(root/'frozen.json',{str(p.relative_to(root)):sha(p) for p in paths})
        root.rename(final)

def steering_collect(args):
    for tag in selected(args):
        root=args.work/'steering'/args.cohort/tag
        cmd=[sys.executable,root/'code/steering.py',args.phase,tag]
        if args.phase=='smoke':run(*cmd)
        else:
            for layer in range(3) if args.layer_index is None else [args.layer_index]:
                for split in range(8) if args.shard is None else [args.shard]:run(*cmd,'--layer-index',layer,'--split',split)

def steering_analyze(args):
    helper=module(HERE/'steering_analysis.py','steering_analysis')
    for tag in selected(args):helper.analyze(args.work/'steering'/args.cohort/tag,tag,HERE/'steering_inputs/original_top10.json')

def plan(args):
    steps=[]
    def add(command,models=None,**kwargs):
        steps.append(dict(command=command,models=models or selected(args),**kwargs))
    add('download');add('banks');add('geometry');add('depth-banks');add('depth-geometry');add('probes-init')
    for phase in ['tokenizer','smoke','collect','aggregate']:add('probes-collect',phase=phase)
    for phase in ['basis','fit','score','report']:add('probes-fit',phase=phase)
    add('probes-sweep');add('probes-select');add('probes-export',['llama31_8b']);add('probes-historical')
    add('sae',['llama31_8b'],checkpoint_required=True)
    for cohort,models in [('original',selected(args)),('common',['llama31_8b'])]:
        add('steering-init',models,cohort=cohort)
        for phase in ['smoke','collect']:add('steering-collect',models,cohort=cohort,phase=phase)
        add('steering-analyze',models,cohort=cohort)
    print(json.dumps(dict(work=str(args.work),stages=steps,
          dependencies=['GPU model downloads and access permissions','SAE checkpoint specified by hash',
          'Static-corpus and behavioral workflows described in companion scientific documentation'],
          inference_executed=False,cached_measurement_fallback=False),indent=2))

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['plan','download','banks','geometry','depth-banks','depth-geometry','probes-init','probes-collect',
                   'probes-fit','probes-sweep','probes-select','probes-export','probes-historical','steering-init','steering-collect','steering-analyze','sae'])
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--models',nargs='+',choices=MODELS)
    p.add_argument('--device',default='auto');p.add_argument('--resume',action='store_true')
    p.add_argument('--phase');p.add_argument('--shard',type=int);p.add_argument('--layer-index',type=int)
    p.add_argument('--cohort',choices=['common','original'],default='original')
    p.add_argument('--gpus',type=int,default=1);p.add_argument('--memory-gib',type=int,default=75)
    p.add_argument('--tasks',nargs='+',choices=['truth','morality'],default=['truth','morality'])
    p.add_argument('--positions',nargs='+',choices=['template_last','user_last'],default=['template_last','user_last'])
    p.add_argument('--sae-checkpoint',type=Path)
    args=p.parse_args(argv);args.work=args.work.resolve()
    if args.command!='plan':
        check_sources()
        args.work.mkdir(parents=True,exist_ok=True)
    if args.command=='sae':
        if args.sae_checkpoint is None:p.error('sae requires --sae-checkpoint')
        helper=module(HERE/'sae.py','fresh_sae');helper.run(args.work,args.sae_checkpoint)
        merge_main_predictions(args.work)
    else:globals()[args.command.replace('-','_')](args)

if __name__=='__main__':main()
