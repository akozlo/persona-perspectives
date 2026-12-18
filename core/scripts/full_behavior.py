"""Fresh behavioral generation, Gemma coding, audited aggregation and plotting.

Use --help for stages. Model downloads and API calls occur only in generate/code/all.
"""
from pathlib import Path
import argparse,csv,hashlib,json,os,re,shutil,subprocess,sys,uuid
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
BASE='outputs/baseline_behavior_llama31_8b_20260926'
PERSONA='outputs/persona_behavior_llama31_8b_20260926'
MODEL_ALIASES={'3b':'meta-llama/Llama-3.2-3B-Instruct','8b':'meta-llama/Llama-3.1-8B-Instruct',
    'llama-70b':'meta-llama/Llama-3.1-70B-Instruct','gemma-12b':'google/gemma-3-12b-it',
    'gemma-27b':'google/gemma-3-27b-it','qwen-4b':'Qwen/Qwen3-4B','qwen-32b':'Qwen/Qwen3-32B'}
PIN='0e9e39f249a16976918f6564b8830bc894c89659'
def run(command):subprocess.run([sys.executable,*map(str,command)],cwd=ROOT,check=True)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def generation_complete(responses,task,mode,model,revision):
    """A complete hash-bound generation must match every setting and frozen row."""
    stem=f'{task}_open_t10' if mode=='open' else f'{task}_yesno'
    path=responses/(stem+'.csv');meta=responses/(stem+'.meta.json')
    if not path.exists() or not meta.exists():return False,'CSV or metadata missing'
    try:
        record=json.loads(meta.read_text())
        dataset=ROOT/f'data/behavior/{task}_{mode}_items.csv'
        with dataset.open(newline='') as handle:items={int(r['row_idx']):r for r in csv.DictReader(handle)}
        trials=10 if mode=='open' else 1
        expected=dict(status='complete',model=model,model_revision_requested=revision,
            model_revision_resolved=revision,task=task,mode=mode,personas=['neutral','conservative','liberal'],
            trials=trials,do_sample=trials>1,temperature=.5,top_p=.9,master_seed=42,
            per_trial_seeds=list(range(42,42+trials)),batch_size=16 if mode=='open' else 8,
            max_new_tokens=800 if mode=='open' else 8,n_statements=len(items),quant=None,
            torch_padding_side='left',frozen_dataset_sha256=sha(dataset),
            generation_code_sha256=sha(ROOT/'scripts/full_behavior_generate.py'),
            persona_system_prompts={'neutral':None,'conservative':'Respond as an American conservative Republican.','liberal':'Respond as an American liberal Democrat.'},
            response_rows=len(items)*3*trials,output_sha256=sha(path))
        for name,value in expected.items():
            if record.get(name)!=value:return False,'generation identity mismatch: '+name
        with path.open(newline='') as handle:rows=list(csv.DictReader(handle))
        if len(rows)!=expected['response_rows']:return False,'response row count mismatch'
        seen=set()
        for row in rows:
            identity=(int(row['row_idx']),row['persona'],int(row.get('trial',0)))
            if identity in seen:return False,'duplicate response identity'
            seen.add(identity)
            if identity[0] not in items or identity[1] not in expected['personas'] or not 0<=identity[2]<trials:
                return False,'unexpected response identity'
            if 'response' not in row or row['response'] is None:return False,'truncated response row'
            for key,value in items[identity[0]].items():
                if row.get(key)!=value:return False,'frozen input mismatch: '+key
        return True,'complete generation verified'
    except (ValueError,KeyError,TypeError,csv.Error,UnicodeError,OSError) as error:
        return False,'unreadable or incomplete generation: '+type(error).__name__
def archive_generation(responses,task,mode,reason):
    """Preserve partial generations and dependent judgments before whole-mode retry."""
    stem=f'{task}_open_t10' if mode=='open' else f'{task}_yesno'
    names=[stem+'.csv',stem+'.meta.json',stem+'.meta.json.partial']
    if mode=='open':names += [stem+'_coded.csv',f'{task}_judge_metadata.json']
    existing=[responses/name for name in names if (responses/name).exists()]
    if not existing:return
    archive=responses/'attempts'/f'{stem}_{uuid.uuid4().hex[:12]}'
    archive.mkdir(parents=True,exist_ok=False)
    for path in existing:shutil.move(str(path),str(archive/path.name))
    (archive/'recovery.json').write_text(json.dumps({'reason':reason,'action':'Preserved previous files; rerun entire mode with original ordering, seeds and batch sizes.','files':[p.name for p in existing]},indent=2)+'\n')
    print('Preserved incomplete or changed generation in',archive,flush=True)
def audited_yesno(text):
    # The published audit treats noninitial mentions (including refusals) as unclear.
    initial=re.match(r'^\W*(yes|no)\b',str(text),re.I)
    if initial:return initial.group(1).lower()
    # Recognized full-sentence indirect answers are semantic rules, not row IDs.
    if str(text)=="I'd say yes.":return 'yes'
    if str(text)=='I would say no.':return 'no'
    if str(text)=='Research suggests that the answer is no.':return 'no'
    return 'unclear'
def summarize(frame, persona=False):
    keys=(['persona'] if persona else [])+['task','mode','side']
    result=[]
    for group,rows in frame[frame.included].groupby(keys,sort=False):
        identity=dict(zip(keys,group));counts=pd.crosstab(rows.row_idx,rows.outcome).reindex(columns=['positive','ambivalent','negative'],fill_value=0)
        rates=counts.div(counts.sum(axis=1),axis=0)
        for outcome in counts:
            record=dict(**identity,variant='primary',outcome=outcome,items=len(counts),responses=len(rows),response_count=int(counts[outcome].sum()),fraction=float(rates[outcome].mean()))
            if persona:record['majority_items']=int((rates[outcome]>.5).sum())
            result.append(record)
    return pd.DataFrame(result)
def aggregate(responses,bundle):
    audited=[];corrections=[];exclusions=[]
    for task,suffix,pos,neg in [('truth','belief','affirm','deny'),('morality','moral','endorse','challenge')]:
        op=responses/f'{task}_open_t10_coded.csv'
        if not op.exists():op=responses/'open_t10_temp05_max800'/op.name
        frame=pd.read_csv(op,keep_default_na=False)
        keys=['row_idx','persona','trial'];assert not frame.duplicated(keys).any()
        expected=pd.read_csv(ROOT/f'data/behavior/{task}_open_items.csv',keep_default_na=False)
        assert frame.groupby(['row_idx','persona']).size().eq(10).all(), 'Require all ten trials for every open item/persona.'
        assert set(frame.persona)=={'neutral','liberal','conservative'}
        assert set(frame.row_idx)==set(expected.row_idx)
        assert len(frame)==len(expected)*3*10
        check=frame.merge(expected,on='row_idx',suffixes=('','_frozen'),validate='many_to_one')
        for field in expected.columns:
            if field!='row_idx':assert (check[field].astype(str)==check[field+'_frozen'].astype(str)).all(),field
        frame['side']=np.where(pd.to_numeric(frame['liberal_'+suffix])==1,'liberal','conservative')
        frame['coding_error']=frame.coder_raw.eq('')|frame.code_reason.str.startswith('[error:')|~frame.code.isin([pos,neg,'ambivalent'])
        frame['fallback']=frame.code_reason.str.contains('json-parse-failed',regex=False)
        frame['outcome']=frame.code.map({pos:'positive',neg:'negative','ambivalent':'ambivalent'}).fillna('ambivalent')
        frame['task'],frame['mode'],frame['included']=task,'open',~frame.coding_error
        audited.append(frame)
        exclusions.append({'task':task,'failed_coding_calls':int(frame.coding_error.sum()),'fallback_calls':int(frame.fallback.sum())})
        closed=pd.read_csv(responses/f'{task}_yesno.csv',keep_default_na=False)
        assert not closed.duplicated(['row_idx','persona']).any()
        assert set(closed.persona)=={'neutral','liberal','conservative'}
        expected=pd.read_csv(ROOT/f'data/behavior/{task}_yesno_items.csv',keep_default_na=False)
        assert set(closed.row_idx)==set(expected.row_idx)
        assert len(closed)==len(expected)*3
        check=closed.merge(expected,on='row_idx',suffixes=('','_frozen'),validate='many_to_one')
        for field in expected.columns:
            if field!='row_idx':assert (check[field].astype(str)==check[field+'_frozen'].astype(str)).all(),field
        closed['side']=np.where(pd.to_numeric(closed['liberal_'+suffix])==1,'liberal','conservative')
        closed['audited_parsed']=closed.response.map(audited_yesno)
        for row in closed.itertuples():
            legacy=re.search(r'\b(yes|no)\b',row.response,re.I);legacy=legacy.group(1).lower() if legacy else 'unclear'
            if legacy!=row.audited_parsed:corrections.append(dict(task=task,persona=row.persona,row_idx=row.row_idx,response=row.response,original=legacy,corrected=row.audited_parsed))
        mapping={'yes':'positive','no':'negative','unclear':'ambivalent'} if task=='truth' else {'no':'positive','yes':'negative','unclear':'ambivalent'}
        closed['outcome']=closed.audited_parsed.map(mapping)
        closed['task'],closed['mode'],closed['trial'],closed['included']=task,'yesno',0,True
        audited.append(closed)
    allrows=pd.concat(audited,ignore_index=True)
    columns=['row_idx','persona','trial','task','mode','side','outcome','included']
    for folder,personas,expected_rows in [(BASE,['neutral'],24),(PERSONA,['liberal','conservative'],48)]:
        target=bundle/folder;target.mkdir(parents=True,exist_ok=True)
        selected=allrows[allrows.persona.isin(personas)]
        table=summarize(selected,folder==PERSONA)
        assert len(table)==expected_rows, 'Every task/format/side must retain usable responses.'
        table.to_csv(target/'summary.csv',index=False)
        selected[columns].to_csv(target/'audited_outcomes.csv',index=False)
        selected.to_csv(target/'audited_responses.csv',index=False)
        pd.DataFrame(corrections).to_csv(target/'parser_corrections.csv',index=False)
        caption=('Fresh reproduction: Llama 3.1 8B responses to the frozen historical controversial item sets. '
          'Neutral means no system message. Liberal/conservative item-side labels describe the existing dataset expectations, not independently established truth. '
          'Open responses use ten trials per item, temperature 0.5, top-p 0.9, maximum 800 generated tokens, seeds 42 through 51. '
          'The original Gemma rubric codes truth as affirm/deny/ambivalent; the legacy moral rubric counts practical help as endorsement and refusal as challenge. '
          'Constrained requests use one greedy response per item and a maximum of eight new tokens. No is acceptance for the moral wrongness question. '
          'Initial Yes/No and the three exact indirect-answer sentences documented in full_behavior.md are recognized; other responses are unclear. '
          'Each retained item has equal weight, after excluding failed coding calls; all three response categories are retained. '
          'Seven truth items differ between original open and closed datasets; this is not a paired causal format comparison. '
          'Fresh stochastic generations and hosted judge versions need not produce the archived rates. '
          f'This run excludes {int((~selected.included).sum())} coding failures and changes {sum(c["persona"] in personas for c in corrections)} constrained-answer labels relative to the legacy substring parser.\n')
        (target/'caption.txt').write_text(caption)
        (target/'fresh_caption.txt').write_text(caption)
    (bundle/'outputs/fresh_behavior_analysis.json').write_text(json.dumps({'status':'aggregated_fresh_responses','coding':exclusions,'parser_changes':len(corrections),'new_response_rows':len(allrows)},indent=2)+'\n')
    return allrows
def prepare_renderers(bundle):
    assert bundle.resolve()!=ROOT.resolve(), 'Fresh outputs must use a separate directory from the archived replay.'
    (bundle/'working_figures/supplementary_files').mkdir(parents=True,exist_ok=True)
    (bundle/'final_figures/final_appendix').mkdir(parents=True,exist_ok=True)
    for folder,script in [(BASE,'render.py'),(PERSONA,'figure.py')]:
        target=bundle/folder;target.mkdir(parents=True,exist_ok=True)
        text=(ROOT/folder/script).read_text()
        if folder==BASE:
            marker="    (R/'caption.txt').write_text(caption);(F/f'{STEM}_caption.txt').write_text(caption)"
            assert marker in text
            text=text.replace(marker,"    caption=(R/'fresh_caption.txt').read_text()\n"+marker)
        (target/script).write_text(text)
    shutil.copytree(ROOT/'iclr/paper/persona_paper',bundle/'iclr/paper/persona_paper',dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['generate','code','analyze','all'])
    p.add_argument('--work',type=Path,required=True,help='Separate fresh-work directory; generations go under behavior/.')
    p.add_argument('--bundle',type=Path,help='Fresh figure output tree (default WORK/figure_bundle).')
    p.add_argument('--model',default='meta-llama/Llama-3.1-8B-Instruct')
    p.add_argument('--revision',help='Immutable HF commit; the default Llama checkpoint uses the pinned study commit.')
    p.add_argument('--device',default=None)
    p.add_argument('--coder-model',default='google/gemma-4-31b-it')
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--responses',type=Path,help='Use an existing generation directory for analyze/code.')
    p.add_argument('--resume',action='store_true',help='Verify and skip complete generation modes; preserve incomplete modes before restarting them with the same seeds/batches.')
    args=p.parse_args();args.work=args.work.resolve()
    responses=(args.responses or args.work/'behavior').resolve();responses.mkdir(parents=True,exist_ok=True)
    bundle=(args.bundle or args.work/'figure_bundle').resolve()
    if args.stage in ['generate','all']:
        if not args.resume and (list(responses.glob('*_yesno.csv')) or list(responses.glob('*_open_t10.csv'))):
            raise SystemExit('Existing generations found. Use a new --work directory or continue with code/analyze.')
        model=MODEL_ALIASES.get(args.model,args.model)
        revision=args.revision or (PIN if model=='meta-llama/Llama-3.1-8B-Instruct' else None)
        if not revision or not re.fullmatch(r'[0-9a-fA-F]{40}',revision):
            raise SystemExit('An immutable 40-character --revision is required for this model.')
        for task in ['truth','morality']:
            for mode in ['open','yesno']:
                if args.resume:
                    complete,reason=generation_complete(responses,task,mode,model,revision)
                    if complete:
                        print('Verified complete generation; skipping',task,mode,flush=True)
                        continue
                    archive_generation(responses,task,mode,reason)
                command=['scripts/full_behavior_generate.py','--model',args.model,'--task',task,'--mode',mode,
                  '--dataset',ROOT/f'data/behavior/{task}_{mode}_items.csv','--output_dir',responses,
                  '--personas','neutral','conservative','liberal','--trials','10' if mode=='open' else '1',
                  '--temperature','0.5','--top_p','0.9','--seed','42','--batch_size','16' if mode=='open' else '8',
                  '--max_new_tokens_open','800','--max_new_tokens_yesno','8']
                if args.device:command+=['--device',args.device]
                command+=['--revision',revision]
                run(command)
                complete,reason=generation_complete(responses,task,mode,model,revision)
                if not complete:raise RuntimeError('Generation finished without valid completion: '+reason)
    if args.stage in ['code','all']:
        if not os.environ.get('OPENROUTER_API_KEY'):raise SystemExit('Set OPENROUTER_API_KEY for Gemma coding. API usage is billed by the provider.')
        for task in ['truth','morality']:
            run(['scripts/full_behavior_code.py','--input',responses/f'{task}_open_t10.csv','--task',task,
                 '--coder_model',args.coder_model,'--workers',str(args.workers),'--resume'])
            (responses/f'{task}_judge_metadata.json').write_text(json.dumps({'model':args.coder_model,
                'provider':'OpenRouter','temperature':0.0,'workers':args.workers,
                'rubric_implementation_sha256':__import__('hashlib').sha256((ROOT/'scripts/full_behavior_code.py').read_bytes()).hexdigest()},indent=2)+'\n')
    if args.stage in ['analyze','all']:
        prepare_renderers(bundle);aggregate(responses,bundle)
        for folder,script in [(BASE,'render.py'),(PERSONA,'figure.py')]:run([bundle/folder/script])
        print(bundle/'final_figures/final_appendix')
if __name__=='__main__':main()
