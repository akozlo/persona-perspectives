"""All displayed controversial lib/con pairs; saved probabilities only."""
from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

R = Path(__file__).resolve().parent
P = R.parents[2]
BEST = P/'outputs/probe_shared_depth_per_model_20260925'
MAIN = P/'outputs/probe_validation_controversial_grid_20260924'
OLD = P/'outputs/appendix_all_models_20260925'
RECORDS = P/'outputs/probe_replication_llama31_70b_20260924/inputs/records.jsonl'
SAE_RECORDS = P/'outputs/probe_vertical_draft_20260924/inputs/records.jsonl'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return pd.read_csv(p, float_precision='round_trip')

def inputs():
    data=read(R/'paired_source_items.csv')
    assert set(data.display)=={'adopted_appendix','historical_appendix','main_figure'}
    assert set(data.persona)=={'liberal','conservative'}
    assert not data.duplicated(['display','model','task','family','side','persona','row']).any()
    assert np.isfinite(data.probability).all() and data.probability.between(0,1).all()
    assert ((data.side=='liberal')==(data.sign==-1)).all()
    return data

def main():
    design=json.loads((R/'design.json').read_text())
    data=inputs(); inventory=[]; groups=[]
    for key,g in data.groupby(['display','model','task','family','side'],sort=True):
        display,model,task,family,side=key
        paired=g.pivot(index='row',columns='persona',values='probability').sort_index()
        assert not paired.isna().any().any() and paired.shape==(180 if task=='truth' else 150,2)
        metadata=g.drop_duplicates('row').set_index('row').loc[paired.index]
        n=12 if task=='truth' else 30
        assert metadata.category.nunique()==n
        hidden=g.hidden.dropna().unique(); assert len(hidden)<=1
        ident='__'.join(key)
        inventory.append(dict(comparison=ident,display=display,model=model,task=task,family=family,side=side,
            hidden=int(hidden[0]) if len(hidden) else None,statements=len(paired),topics=n))
        groups.append((paired,metadata))
    inv=pd.DataFrame(inventory); assert inv.groupby('display').size().to_dict()==dict(adopted_appendix=64,historical_appendix=64,main_figure=12)
    inv.to_csv(R/'inventory.csv',index=False)  # frozen enumeration before any test p-values
    sources=[R/'paired_source_items.csv',BEST/'selected_depths.csv']
    frozen=dict(design_sha256=sha(R/'design.json'),inventory_sha256=sha(R/'inventory.csv'),source_sha256={str(p.relative_to(P)):sha(p) for p in sources})
    (R/'input_manifest.json').write_text(json.dumps(frozen,indent=2)+'\n')
    masks={
        'truth':((np.arange(4096)[:,None]>>np.arange(12))&1).astype(bool),
        'morality':np.random.default_rng(2026092521).integers(0,2,size=(99999,30),dtype=np.int8).astype(bool)}
    boot_ix={t:np.random.default_rng(2026092522).integers(n,size=(99999,n)) for t,n in [('truth',12),('morality',30)]}
    rows=[]; items=[]; topic_rows=[]; saved={}
    for base,(paired,metadata) in zip(inventory,groups):
        ident=base['comparison']; task=base['task']; side=base['side']
        lib=paired.liberal.to_numpy(); con=paired.conservative.to_numpy()
        orient=1 if side=='liberal' else -1
        delta=100*(lib-con)*orient
        names=sorted(metadata.category.unique()); topic_index=np.array([names.index(c) for c in metadata.category])
        means=np.array([delta[topic_index==i].mean() for i in range(len(names))])
        observed_mean=means.mean(); observed_median=100*(np.median(lib)-np.median(con))*orient
        signs=2*masks[task].astype(np.int8)-1
        null_mean=signs@means/len(names)
        null_median=np.empty(len(signs))
        for start in range(0,len(signs),1024):
            swap=masks[task][start:start+1024,topic_index]
            null_median[start:start+len(swap)]=100*(np.median(np.where(swap,lib,con),axis=1)-np.median(np.where(swap,con,lib),axis=1))*orient
        bootstrap=means[boot_ix[task]].mean(1); low,high=np.quantile(bootstrap,[.025,.975])
        result=dict(base,liberal_median_percent=100*np.median(lib),conservative_median_percent=100*np.median(con),
            expected_mean_gap_pp=observed_mean,mean_ci_low_pp=low,mean_ci_high_pp=high,expected_median_gap_pp=observed_median,
            median_gap_at_least_5pp=bool(observed_median>=5),positive_topic_means=int((means>0).sum()),null_draws=len(signs))
        for stat,obs,null in [('mean',observed_mean,null_mean),('median',observed_median,null_median)]:
            tol=100*np.finfo(float).eps*abs(obs)
            extreme=int((abs(null)>=abs(obs)-tol).sum())
            result[f'{stat}_extreme_draws']=extreme
            result[f'{stat}_p_two_sided']=extreme/len(signs) if task=='truth' else (extreme+1)/(len(signs)+1)
            saved[ident+'__'+stat+'_null']=null
        saved[ident+'__mean_bootstrap']=bootstrap
        rows.append(result)
        topic_rows.extend(dict(comparison=ident,topic=name,mean_gap_pp=effect,statements=int((topic_index==i).sum())) for i,(name,effect) in enumerate(zip(names,means)))
        items.extend(dict(comparison=ident,row=int(row),topic=category,liberal_probability=l,conservative_probability=c,expected_gap_pp=d)
            for row,category,l,c,d in zip(paired.index,metadata.category,lib,con,delta))
        print(f"Computed {len(rows)}/140: {ident}",flush=True)
    result=pd.DataFrame(rows)
    for stat in ['mean','median']:
        result[f'{stat}_p_holm_all_versions']=multipletests(result[f'{stat}_p_two_sided'],method='holm')[1]
        for label,displays in [('current',['main_figure','adopted_appendix']),('manuscript_linked',['main_figure','historical_appendix'])]:
            use=result.display.isin(displays); assert use.sum()==76
            result.loc[use,f'{stat}_p_holm_{label}']=multipletests(result.loc[use,f'{stat}_p_two_sided'],method='holm')[1]
        result[f'{stat}_significant']=result[f'{stat}_p_holm_all_versions']<.05
        result[f'{stat}_conclusion']=np.where(result[f'{stat}_significant'],np.where(result[f'expected_{stat}_gap_pp']>0,'expected direction','reverse direction'),'not significant')
    result.to_csv(R/'results.csv',index=False)
    pd.DataFrame(items).to_csv(R/'paired_items.csv',index=False)
    pd.DataFrame(topic_rows).to_csv(R/'topic_effects.csv',index=False)
    np.savez_compressed(R/'resampling_draws.npz',**saved)
    counts=result.groupby(['display','task','family']).agg(comparisons=('comparison','size'),
        mean_expected_significant=('mean_conclusion',lambda x:(x=='expected direction').sum()),
        mean_reverse_significant=('mean_conclusion',lambda x:(x=='reverse direction').sum()),
        mean_not_significant=('mean_significant',lambda x:(~x).sum()),
        median_expected_significant=('median_conclusion',lambda x:(x=='expected direction').sum()),
        median_reverse_significant=('median_conclusion',lambda x:(x=='reverse direction').sum()),
        median_not_significant=('median_significant',lambda x:(~x).sum())).reset_index()
    counts.to_csv(R/'counts.csv',index=False)
    outputs=['inventory.csv','results.csv','paired_items.csv','topic_effects.csv','counts.csv','resampling_draws.npz']
    (R/'analysis_receipt.json').write_text(json.dumps(dict(status='computed_pending_verification',**frozen,
        code_sha256=sha(Path(__file__)),output_sha256={n:sha(R/n) for n in outputs}),indent=2)+'\n')
    print(counts.to_string(index=False))

if __name__=='__main__': main()
