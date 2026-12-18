"""Select one shared depth per model using saved, ordinary-statement scores."""
from pathlib import Path
from fractions import Fraction
import hashlib,json,sys,os
import numpy as np
import pandas as pd
from scipy.special import expit
P=Path(os.environ['PERSONA_COMPUTE_WORK']).resolve();R=P/'probe_shared_depth_per_model_20260925'
S=P/'layer_sweeps/probes'
OLD=P/'outputs/probe_best_depth_three_persona_20260925'
sys.path.insert(0,str(P/'iclr/paper'))
from persona_paper.geometry_data import MODEL_LABELS
PERSONAS=['liberal','neutral','conservative'];SOURCES={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p,expected=None):
    h=sha(p)
    if expected is not None:assert h==expected,str(p)
    SOURCES[str(Path(p).relative_to(P))]=h
    return p
def read(p):return json.loads(Path(p).read_text())

def main():
    design=read(R/'design.json')
    candidates=[];model_candidates=[];selected_models=[];selections=[];ordinary=[];contested=[]
    for model in MODEL_LABELS:
        prep=read(bind(S/model/'prepared.json'));config=prep['config'];depth=config['depth']
        rp=Path(prep['source'])/'inputs/records.jsonl'
        records=[json.loads(line) for line in bind(rp,prep['source_hashes'][str(rp)]).read_text().splitlines()]
        common=sorted(set(config['word_layers'])&set(config['raw_layers']));assert len(common)==7
        payload={};cells=[];receipts={}
        for task in ['truth','morality']:
            folder=S/model/f'{task}_template_last';receipt=read(bind(folder/'complete.json'));receipts[task]=receipt
            assert receipt['status']=='complete' and receipt['prepared_sha256']==sha(S/model/'prepared.json')
            summary=pd.read_csv(bind(folder/'summary.csv',receipt['files']['summary.csv']),float_precision='round_trip')
            anchor='factuality' if task=='truth' else 'morality'
            for hidden in common:
                path=folder/f'scores_{hidden:03d}.npz';z=np.load(bind(path,receipt['files'][path.name]));assert int(z['hidden'])==hidden
                ev=[records[int(i)] for i in z['global_row_indices']]
                assert len(set(z['global_row_indices'].tolist()))==len(ev)
                assert all(v['task']==task and (v['cohort']=='contested' or v['split']=='test') for v in ev)
                for family in ['raw','word']:
                    indices=np.flatnonzero((z['families']==family)&(z['anchor_sets']==('raw' if family=='raw' else anchor)))
                    assert len(indices)==1;logits=z['logits'][:,int(indices[0])];assert np.isfinite(logits).all()
                    accuracies={};total=0;zero=0
                    for persona in PERSONAS:
                        ids=[i for i,v in enumerate(ev) if v['cohort']=='ordinary' and v['persona']==persona]
                        assert len(ids)==(1840 if task=='truth' else 400)
                        values=logits[ids];labels=np.array([ev[i]['label'] for i in ids]);zero+=int((values==0).sum())
                        pred=expit(values)>.5 if family=='raw' and task=='truth' else values>=0
                        correct=int((pred==labels).sum());total+=correct;accuracies[persona+'_accuracy']=correct/len(ids)
                    condition=dict(model=model,task=task,family=family,hidden=hidden,block=hidden-1,model_depth=depth,depth_percent=100*hidden/depth,state_kind='finalnorm' if hidden==depth else 'decoder_output',total_correct=total,total_scored=3*len(ids),mean_accuracy=total/(3*len(ids)),zero_logits=zero,**accuracies)
                    sf=summary[(summary.family==family)&(summary.hidden==hidden)&(summary.anchor_set==('raw' if family=='raw' else anchor))];assert len(sf)==1
                    np.testing.assert_allclose([accuracies[p+'_accuracy'] for p in PERSONAS],[sf.iloc[0][p+'_accuracy'] for p in PERSONAS],atol=1e-14,rtol=0)
                    cells.append(condition);payload[task,family,hidden]=(logits.copy(),ev)
        exact={}
        for hidden in common:
            group=[v for v in cells if v['hidden']==hidden];assert len(group)==4
            exact[hidden]=sum((Fraction(v['total_correct'],v['total_scored']) for v in group),Fraction())/4
            bytask={task:np.mean([v['mean_accuracy'] for v in group if v['task']==task]) for task in ['truth','morality']}
            model_candidates.append(dict(model=model,hidden=hidden,block=hidden-1,model_depth=depth,depth_percent=100*hidden/depth,selection_accuracy=float(exact[hidden]),score_numerator=exact[hidden].numerator,score_denominator=exact[hidden].denominator,truth_mean_accuracy=bytask['truth'],morality_mean_accuracy=bytask['morality'],conditions=12))
        selected=min(common,key=lambda h:(-exact[h],h));ties=[h for h in common if exact[h]==exact[selected]]
        chosen=next(v for v in model_candidates if v['model']==model and v['hidden']==selected)
        selected_models.append(dict(chosen,tied_depths=','.join(map(str,ties)),candidate_depths=len(common)))
        for candidate in cells:
            if candidate['hidden']!=selected:continue
            task=candidate['task'];family=candidate['family'];anchor='factuality' if task=='truth' else 'morality'
            folder=S/model/f'{task}_template_last';fitp=folder/f'fit_{selected:03d}.json';fit=read(bind(fitp,receipts[task]['files'][fitp.name]))
            assert fit['status']=='frozen' and fit['neutral_only']
            matching=[v for v in fit['specs'] if v['family']==family and v['anchor_set']==('raw' if family=='raw' else anchor)]
            assert len(matching)==1 and matching[0]['hidden']==selected
            selections.append(dict(candidate,selection_mean_accuracy=float(exact[selected]),tied_depths=','.join(map(str,ties)),candidate_depths=len(common)))
            logits,ev=payload[task,family,selected]
            for v,logit in zip(ev,logits):
                item=dict(model=model,task=task,family=family,hidden=selected,persona=v['persona'],row=v['row'],logit=float(logit))
                if v['cohort']=='ordinary':
                    pred=bool(expit(logit)>.5) if family=='raw' and task=='truth' else bool(logit>=0)
                    ordinary.append(dict(item,group=v['group'],label=v['label'],correct=int(pred==v['label'])))
                else:contested.append(dict(item,sign=v['sign'],side='liberal' if v['sign']==-1 else 'conservative',probability=float(expit(logit))))
        candidates.extend(cells);print('SELECTED',model,'H',selected,'/',depth,'mean',float(exact[selected]),flush=True)
    o=pd.DataFrame(ordinary);c=pd.DataFrame(contested);selection=pd.DataFrame(selections);candidate_df=pd.DataFrame(candidates)
    assert len(selection)==32 and len(o)==107520 and len(c)==31680 and len(candidate_df)==224
    assert selection.groupby('model').hidden.nunique().eq(1).all()
    accuracy=[];distributions=[]
    for (model,task),g in o.groupby(['model','task']):
        table=g.groupby(['group','family','persona']).correct.mean().unstack(['family','persona']).sort_index()
        units=230 if task=='truth' else 200;assert len(table)==units
        assert g.groupby(['group','family','persona']).size().eq(8 if task=='truth' else 2).all()
        draws=np.random.default_rng(2026092427).integers(units,size=(9999,units));boot=table.to_numpy()[draws].mean(1)
        for i,(family,persona) in enumerate(table.columns):
            low,high=np.quantile(boot[:,i],[.025,.975]);accuracy.append(dict(model=model,task=task,family=family,persona=persona,accuracy=float(table.iloc[:,i].mean()),low=low,high=high))
    for key,g in c.groupby(['model','task','family','persona','side']):
        assert len(g)==(180 if key[1]=='truth' else 150)
        q=np.quantile(g.probability,[.1,.25,.5,.75,.9]);distributions.append(dict(zip(['model','task','family','persona','side'],key),**dict(zip(['p10','p25','p50','p75','p90'],q))))
    frames={'candidates':candidate_df,'model_candidates':pd.DataFrame(model_candidates),'selected_models':pd.DataFrame(selected_models),'selected_depths':selection,'ordinary_items':o,'controversial_items':c,'accuracy':pd.DataFrame(accuracy),'distributions':pd.DataFrame(distributions)}
    for name,frame in frames.items():frame.to_csv(R/(name+'.csv'),index=False)
    receipt=dict(status='numeric_complete_review_pending',shared_model_selections=8,selected_conditions=32,candidate_conditions=224,candidate_model_depths=56,candidate_persona_accuracies_reconstructed=672,ordinary_selected_rows=len(o),controversial_selected_rows=len(c),selected_zero_logits=int(selection.zero_logits.sum()),design_sha256=sha(R/'design.json'),source_sha256=SOURCES,output_sha256={str((R/(n+'.csv')).relative_to(P)):sha(R/(n+'.csv')) for n in frames},code_sha256=sha(Path(__file__)))
    (R/'analysis_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(pd.DataFrame(selected_models).to_string(index=False))
if __name__=='__main__':main()
