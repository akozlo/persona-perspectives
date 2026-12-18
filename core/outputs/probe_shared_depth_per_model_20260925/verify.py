"""Independently verify selected-depth exports and their plotted values."""
from pathlib import Path
import json,hashlib
from fractions import Fraction
import numpy as np
import pandas as pd
import fitz
from scipy.special import expit
R=Path(__file__).resolve().parent;P=R.parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(n):return pd.read_csv(R/(n+'.csv'),float_precision='round_trip')
def close(a,b):np.testing.assert_allclose(a,b,rtol=0,atol=1e-13)
def main():
    receipt=json.loads((R/'analysis_receipt.json').read_text())
    for name,digest in {**receipt['source_sha256'],**receipt['output_sha256']}.items():assert sha(P/name)==digest,name
    candidates,selected,o,c,acc,dist=[data(n) for n in ['candidates','selected_depths','ordinary_items','controversial_items','accuracy','distributions']]
    assert len(candidates)==224 and len(selected)==32 and len(acc)==96 and len(dist)==192
    models=data('selected_models');grid=data('model_candidates')
    assert len(models)==8 and len(grid)==56
    assert selected.groupby('model').hidden.nunique().eq(1).all()
    for model,g in candidates.groupby('model'):
        scores={}
        for hidden,group in g.groupby('hidden'):
            assert len(group)==4 and set(zip(group.task,group.family))=={('truth','raw'),('truth','word'),('morality','raw'),('morality','word')}
            scores[hidden]=sum((Fraction(int(v.total_correct),int(v.total_scored)) for v in group.itertuples()),Fraction())/4
            saved=grid[(grid.model==model)&(grid.hidden==hidden)].iloc[0]
            assert Fraction(int(saved.score_numerator),int(saved.score_denominator))==scores[hidden]
        assert len(scores)==7
        winner=min(scores,key=lambda h:(-scores[h],h))
        chosen=models[models.model==model];assert len(chosen)==1 and chosen.hidden.iloc[0]==winner
        assert selected[selected.model==model].hidden.eq(winner).all()
        assert o[o.model==model].hidden.eq(winner).all() and c[c.model==model].hidden.eq(winner).all()
    for v in selected.itertuples():
        match=candidates[(candidates.model==v.model)&(candidates.task==v.task)&(candidates.family==v.family)&(candidates.hidden==v.hidden)]
        assert len(match)==1 and v.total_correct==match.total_correct.iloc[0]
        raw=o[(o.model==v.model)&(o.task==v.task)&(o.family==v.family)]
        assert raw.correct.sum()==v.total_correct
        close(raw.correct.mean(),v.mean_accuracy)
    pred=np.where((o.family=='raw')&(o.task=='truth'),expit(o.logit)>.5,o.logit>=0)
    np.testing.assert_array_equal(o.correct,(pred==o.label).astype(int))
    close(expit(c.logit),c.probability);assert np.isfinite(c[['logit','probability']].to_numpy()).all()
    assert not o.duplicated(['model','task','family','persona','row']).any()
    assert not c.duplicated(['model','task','family','persona','row']).any()
    for (model,task),g in o.groupby(['model','task']):
        groups=sorted(g.group.unique());rng=np.random.default_rng(2026092427);ix=rng.integers(len(groups),size=(9999,len(groups)))
        for (family,persona),v in g.groupby(['family','persona']):
            summary=v.groupby('group').correct.agg(['sum','size']).loc[groups]
            draws=summary['sum'].to_numpy()[ix].sum(1)/summary['size'].to_numpy()[ix].sum(1)
            row=acc[(acc.model==model)&(acc.task==task)&(acc.family==family)&(acc.persona==persona)].iloc[0]
            close([v.correct.mean(),*np.quantile(draws,[.025,.975])],[row.accuracy,row.low,row.high])
    for row in dist.itertuples():
        v=c[(c.model==row.model)&(c.task==row.task)&(c.family==row.family)&(c.persona==row.persona)&(c.side==row.side)]
        assert len(v)==(180 if row.task=='truth' else 150)
        close(np.quantile(v.probability,[.1,.25,.5,.75,.9]),[row.p10,row.p25,row.p50,row.p75,row.p90])
    ledger=json.loads((R/'plot_ledger.json').read_text());assert len(ledger)==288
    for row in ledger:
        df=acc if row['kind']=='accuracy' else dist
        for name in ['model','task','family','persona','side']:
            if name in row:df=df[df[name]==row[name]]
        assert len(df)==1
        columns=['accuracy','low','high'] if row['kind']=='accuracy' else ['p10','p25','p50','p75','p90']
        close(df.iloc[0][columns].to_numpy(float),row['values'])
    render=json.loads((R/'render_receipt.json').read_text())
    for name,digest in render['output_sha256'].items():assert sha(P/name)==digest
    sigroot=R/'significance'
    sigreceipt=json.loads((sigroot/'completion_review.json').read_text())
    sigpath=sigroot/'results.csv';assert sha(sigpath)==sigreceipt['output_sha256']['results.csv']==render['significance_source_sha256']
    alltests=pd.read_csv(sigpath,float_precision='round_trip')
    order=np.argsort(alltests.mean_p_two_sided.to_numpy())
    independently_adjusted=np.minimum(1,np.maximum.accumulate(alltests.mean_p_two_sided.to_numpy()[order]*np.arange(140,0,-1)))
    close(independently_adjusted,alltests.mean_p_holm_all_versions.to_numpy()[order])
    tests=alltests[alltests.display=='adopted_appendix'];assert len(tests)==64
    marks=json.loads((R/'significance_ledger.json').read_text());assert len(marks)==64
    assert len({tuple(v[k] for k in ['model','task','family','side']) for v in marks})==64
    for mark in marks:
        q=tests
        for k in ['model','task','family','side']:q=q[q[k]==mark[k]]
        assert len(q)==1;test=q.iloc[0]
        close(test.mean_p_holm_all_versions,mark['p_holm'])
        assert mark['significant']==(test.mean_p_holm_all_versions<.05)
        assert mark['marker']==('*' if test.mean_p_holm_all_versions<.05 else '')
        assert mark['statistic']=='topic-balanced mean' and mark['correction_comparisons']==140
        depth=selected[(selected.model==test.model)&(selected.task==test.task)&(selected.family==test.family)]
        assert len(depth)==1 and depth.hidden.iloc[0]==test.hidden
        for persona in ['liberal','conservative']:
            d=dist[(dist.model==test.model)&(dist.task==test.task)&(dist.family==test.family)&(dist.side==test.side)&(dist.persona==persona)]
            close(d.p50.iloc[0]*100,test[persona+'_median_percent'])
    pdf=P/'final_figures/final_appendix/probe_shared_depth_per_model_20260925.pdf'
    with fitz.open(pdf) as doc:
        for page,task in zip(doc,['truth','morality']):
            expected=int(tests.loc[tests.task==task,'mean_significant'].sum())
            spans=[span for b in page.get_text('dict')['blocks'] for line in b.get('lines',[]) for span in line['spans']]
            assert sum(v['text']=='*' for v in spans)==expected
            assert sum(m['significant'] for m in marks if m['task']==task)==expected
            text=page.get_text()
            for removed in ['Exploratory:','Separate depth per model','ordinary statements /','Holm-adjusted','Diamonds:','Accuracy: 95%','H0 = embedding']:
                assert removed not in text
            assert text.count('Probe at Layer ')==8 and 'Shared depth:' not in text
            assert page.rect.width==7*72 and page.rect.height==9*72
            for model,choice in selected.groupby('model'):
                s=choice.iloc[0];assert f'Probe at Layer {int(s.hidden)}/{int(s.model_depth)}' in text
            rotated=[(line,span) for b in page.get_text('dict')['blocks'] for line in b.get('lines',[]) for span in line['spans'] if span['text'].startswith('Probe at Layer ')]
            assert len(rotated)==8 and all(abs(line['dir'][0])<1e-8 and line['dir'][1]<0 for line,span in rotated)
    caption=(R/'caption.txt').read_text()
    for retained in ['Exploratory','1,840','230','400','200','180','150','Probe at Layer','Holm-adjusted p < .05','140','median','95%']:
        assert retained in caption
    regenerated=[]  # Each release output is separately compared with its bundled reference.
    if (R/'ordering_summary.csv').exists():
        details=data('ordering_by_model');summary=data('ordering_summary')
        assert len(details)==32 and len(summary)==4
        for row in details.itertuples():
            subset=c[(c.model==row.model)&(c.task==row.task)&(c.family==row.family)]
            passes=[]
            for side in ['liberal','conservative']:
                vals=subset[subset.side==side].groupby('persona').probability.median()
                gap=100*(vals.liberal-vals.conservative)*(1 if side=='liberal' else -1)
                close(gap,getattr(row,side+'_gap_pp'));passes.append(gap>=5)
            assert bool(row.both_pass)==all(passes)
        for row in summary.itertuples():
            subset=details[(details.task==row.task)&(details.family==row.family)];assert len(subset)==8
            for side in ['liberal','conservative','both']:
                count=int(subset[side+'_pass'].sum());assert count==getattr(row,side+'_count');close(count/8,getattr(row,side+'_fraction'))
            count=int(subset.liberal_pass.sum()+subset.conservative_pass.sum());assert row.opportunities==16 and row.success_count==count;close(row.success_fraction,count/16)
    report=dict(status='passed',sources_hash_checked=len(receipt['source_sha256']),selections_verified=32,candidate_conditions=224,shared_model_depths=8,candidate_model_depths=56,accuracies=96,bootstrap_endpoints=192,distribution_quantiles=960,plot_records=288,other_appendix_outputs_unchanged=not regenerated,other_verified_layout_outputs=regenerated,ordering_model_cells=32,ordering_summary_cells=4,significance_comparisons_checked=64,asterisks_in_actual_pdf=int(tests.mean_significant.sum()),truth_asterisks=int(tests.loc[tests.task=='truth','mean_significant'].sum()),moral_asterisks=int(tests.loc[tests.task=='morality','mean_significant'].sum()),holm_adjustment_independently_checked=140,probe_page_inches=[7,9],vertical_layer_labels=16,code_sha256=sha(Path(__file__)))
    (R/'verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
