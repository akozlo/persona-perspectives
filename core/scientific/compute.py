#!/usr/bin/env python3
"""Plan or execute the complete fresh-compute workflow in an isolated work tree."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent
MODELS=list(json.loads((HERE/'model_registry.json').read_text()))

def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):value.update(block)
    return value.hexdigest()

def save_state(path,record):
    temporary=path.with_name(path.name+'.partial')
    temporary.write_text(json.dumps(record,indent=2)+'\n')
    temporary.replace(path)

def preflight(args,steps):
    if os.name!='posix':raise ValueError('Full compute requires POSIX/Linux for checkpoint locking; CPU figure replay is portable')
    manifest=BUNDLE/'release_manifest.json'
    if manifest.is_file():
        for name,expected in json.loads(manifest.read_text())['files'].items():
            if digest(BUNDLE/name)!=expected:raise ValueError('Release source/input changed: '+name)
    if not os.environ.get('OPENROUTER_API_KEY'):
        raise ValueError('Full behavioral coding requires OPENROUTER_API_KEY; configure your own provider credentials before --execute')
    declarations=json.loads((HERE/'inputs/static/corpora.json').read_text())
    for side,entry in declarations.items():
        path=args.corpus_dir/entry['path']
        if not path.is_file():raise FileNotFoundError('Missing exact '+side+' corpus: '+str(path))
        print('Checking external corpus:',side,flush=True)
        if digest(path)!=entry['sha256']:raise ValueError('External corpus SHA-256 differs from the adopted study: '+str(path))
    environments={
        'CPU':(args.cpu_python,'import numpy,scipy,pandas,h5py,sklearn,fitz,matplotlib,statsmodels'),
        'Llama':(args.llama_python,"import torch,transformers,accelerate,h5py,pandas,requests; assert transformers.__version__ == '4.57.6', 'Use the recorded Llama environment'"),
        'Newer models':(args.newer_python,"import torch,transformers,accelerate,h5py,pandas,requests; assert transformers.__version__ == '5.5.4', 'Use the recorded newer-model environment'"),
        'Static':(args.static_python,'import numpy,scipy,gensim'),
    }
    for label,(executable,code) in environments.items():
        if shutil.which(str(executable)) is None:raise FileNotFoundError(label+' Python executable missing: '+str(executable))
        print('Checking environment:',label,flush=True)
        subprocess.run([str(executable),'-c',code],check=True)

def plan(args):
    work=args.work.resolve();steps=[]
    def add(key,python,script,argv=(),environment=None):
        steps.append(dict(id=key,argv=[str(python),str(BUNDLE/script),*map(str,argv)],environment=environment or {}))
    def scientific(key,command,python,args2=(),gpu_count=None):
        environment={}
        if gpu_count:
            devices=args.gpu_devices.split(',')
            if len(devices)<gpu_count:raise ValueError('Insufficient --gpu-devices for '+key)
            environment['CUDA_VISIBLE_DEVICES']=','.join(devices[:gpu_count])
        add(key,python,'scientific/run.py',[command,'--work',work,*args2],environment)
    for tag in MODELS:
        gpu=args.llama_python if tag.startswith('llama') else args.newer_python
        gpu_count=args.llama70b_gpus if tag=='llama31_70b' else 1
        models=['--models',tag]
        scientific(tag+'/download','download',gpu,models)
        scientific(tag+'/banks','banks',gpu,[*models,'--resume'],gpu_count=gpu_count)
        scientific(tag+'/geometry','geometry',args.cpu_python,models)
        if not tag.startswith('llama'):
            scientific(tag+'/depth-banks','depth-banks',gpu,[*models,'--resume'],gpu_count=gpu_count)
        scientific(tag+'/depth-geometry','depth-geometry',args.cpu_python,models)
        scientific(tag+'/probe-init','probes-init',args.cpu_python,[*models,'--gpus',gpu_count,'--memory-gib',args.memory_gib])
        for phase in ['tokenizer','smoke','collect','aggregate']:
            scientific(tag+'/probe-'+phase,'probes-collect',gpu,[*models,'--phase',phase],gpu_count=gpu_count)
        for phase in ['basis','fit','score','report']:
            scientific(tag+'/probe-'+phase,'probes-fit',args.cpu_python,[*models,'--phase',phase])
        scientific(tag+'/probe-sweep','probes-sweep',args.cpu_python,models)
        scientific(tag+'/steering-init','steering-init',args.cpu_python,[*models,'--cohort','original'])
        for phase in ['smoke','collect']:
            scientific(tag+'/steering-'+phase,'steering-collect',gpu,[*models,'--cohort','original','--phase',phase],gpu_count=gpu_count)
        scientific(tag+'/steering-analysis','steering-analyze',args.cpu_python,[*models,'--cohort','original'])
    scientific('common/steering-init','steering-init',args.cpu_python,['--models','llama31_8b','--cohort','common'])
    for phase in ['smoke','collect']:
        scientific('common/steering-'+phase,'steering-collect',args.llama_python,['--models','llama31_8b','--cohort','common','--phase',phase],gpu_count=1)
    scientific('common/steering-analysis','steering-analyze',args.cpu_python,['--models','llama31_8b','--cohort','common'])
    scientific('probe/shared-depth','probes-select',args.cpu_python)
    scientific('probe/historical-family','probes-historical',args.cpu_python)
    add('sae/download',args.llama_python,'scientific/download_sae.py',['--output',work/'checkpoints/andyrdt.pt'])
    scientific('sae/encode-fit-score','sae',args.llama_python,['--sae-checkpoint',work/'checkpoints/andyrdt.pt'],gpu_count=1)
    scientific('probe/main-export','probes-export',args.cpu_python)
    add('static/train',args.static_python,'scientific/static_compute.py',['train','--corpus-dir',args.corpus_dir,'--work',work,'--workers',args.static_workers],{'PYTHONHASHSEED':'0'})
    add('static/export',args.cpu_python,'scientific/static_compute.py',['export','--work',work])
    gpu_env={'CUDA_VISIBLE_DEVICES':args.gpu_devices.split(',')[0]}
    add('behavior/generate',args.llama_python,'scripts/full_behavior.py',['generate','--work',work,'--bundle',work/'figure_bundle','--resume'],gpu_env)
    add('behavior/code',args.newer_python,'scripts/full_behavior.py',['code','--work',work,'--bundle',work/'figure_bundle'],gpu_env)
    add('behavior/analyze',args.cpu_python,'scripts/full_behavior.py',['analyze','--work',work,'--bundle',work/'figure_bundle'])
    add('figures/main',args.cpu_python,'scientific/render_main.py',['--work',work,'--figures','geometry','top4','spillovers','probes','depth'])
    add('figures/appendix',args.cpu_python,'scientific/render_appendix.py',['--work',work])
    add('figures/finalize',args.cpu_python,'scientific/finalize.py',['--work',work])
    return steps

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--corpus-dir',type=Path,required=True,help='External exact preprocessed liberal/conservative corpus files')
    p.add_argument('--cpu-python',default=sys.executable)
    p.add_argument('--llama-python',default=sys.executable)
    p.add_argument('--newer-python',default=sys.executable)
    p.add_argument('--static-python',default=sys.executable)
    p.add_argument('--memory-gib',type=int,default=75)
    p.add_argument('--gpu-devices',default=os.environ.get('CUDA_VISIBLE_DEVICES','0,1'),help='Comma-separated available CUDA device IDs; each step selects the needed prefix')
    p.add_argument('--llama70b-gpus',type=int,default=2,help='GPU count for the fully resident Llama 70B model')
    p.add_argument('--static-workers',type=int,default=8)
    p.add_argument('--execute',action='store_true',help='Run all explicit model downloads, inference, fitting, and figures')
    p.add_argument('--resume',action='store_true',help='Continue exactly the same recorded command plan after interruption')
    p.add_argument('--json',action='store_true',help='Print machine-readable command plan')
    args=p.parse_args(argv);args.work=args.work.resolve();args.corpus_dir=args.corpus_dir.resolve()
    if args.work==BUNDLE or BUNDLE in args.work.parents:
        p.error('--work must be outside the immutable release directory')
    steps=plan(args)
    if not args.execute:
        if args.json:print(json.dumps({'steps':steps,'cached_results_used':False},indent=2))
        else:
            for s in steps:print(s['id']+'\n  '+shlex.join(s['argv']))
            print('\nPass --execute to run this plan. See scientific/README.md for environments and external corpus inputs.')
        return
    missing=[str(Path(s['argv'][1]).relative_to(BUNDLE)) for s in steps if not Path(s['argv'][1]).is_file()]
    if missing:raise FileNotFoundError('Incomplete release compute scripts: '+', '.join(sorted(set(missing))))
    if not args.corpus_dir.is_dir():raise FileNotFoundError('External corpus directory is required: '+str(args.corpus_dir))
    preflight(args,steps)
    package_manifest=BUNDLE/'release_manifest.json'
    source_manifest=HERE/'source_manifest.json'
    source_identity={str(p.relative_to(BUNDLE)):hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [source_manifest,package_manifest] if p.is_file()}
    identity=hashlib.sha256(json.dumps(dict(steps=steps,sources=source_identity),sort_keys=True).encode()).hexdigest()
    args.work.mkdir(parents=True,exist_ok=True);state=args.work/'compute_state.json'
    if state.exists():
        if not args.resume:raise FileExistsError('A compute state exists; use --resume for its unchanged command plan')
        record=json.loads(state.read_text())
        if record['plan_sha256']!=identity:raise ValueError('Cannot resume a changed command plan')
    else:
        record=dict(status='running',plan_sha256=identity,steps=steps,completed=[])
        save_state(state,record)
    for step in steps:
        if step['id'] in record['completed']:
            print('DONE',step['id'],flush=True);continue
        print('RUN',step['id'],shlex.join(step['argv']),flush=True)
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg',**step['environment'])
        subprocess.run(step['argv'],env=env,check=True,cwd=BUNDLE)
        record['completed'].append(step['id']);save_state(state,record)
    record['status']='complete';save_state(state,record)
    print('Fresh scientific compute and figure generation complete:',args.work)

if __name__=='__main__':main()
