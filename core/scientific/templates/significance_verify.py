"""Independent reconstruction of source pairing, null statistics and corrections."""
from pathlib import Path
import json,itertools
import numpy as np
import pandas as pd
from scipy.special import expit
from analyze import R,P,MAIN,OLD,BEST,read,sha,inputs

def main():
    receipt=json.loads((R/'analysis_receipt.json').read_text())
    for p,h in receipt['source_sha256'].items(): assert sha(P/p)==h
    for p,h in receipt['output_sha256'].items(): assert sha(R/p)==h
    assert sha(R/'design.json')==receipt['design_sha256']
    result=read(R/'results.csv'); items=read(R/'paired_items.csv'); topics=read(R/'topic_effects.csv')
    raw=inputs(); saved=np.load(R/'resampling_draws.npz')
    exact_checked=0; median_checked=0; item_checked=0
    for row in result.itertuples():
        g=raw[(raw.display==row.display)&(raw.model==row.model)&(raw.task==row.task)&(raw.family==row.family)&(raw.side==row.side)]
        source=g.pivot(index='row',columns='persona',values='probability').sort_index()
        v=items[items.comparison==row.comparison].sort_values('row')
        np.testing.assert_array_equal(source.index,v.row)
        np.testing.assert_array_equal(source[['liberal','conservative']].to_numpy(),v[['liberal_probability','conservative_probability']].to_numpy())
        sign=1 if row.side=='liberal' else -1
        expected=100*(source.liberal-source.conservative).to_numpy()*sign
        np.testing.assert_allclose(v.expected_gap_pp,expected,atol=1e-13,rtol=1e-14)
        item_checked+=len(v)
        table=topics[topics.comparison==row.comparison].sort_values('topic')
        independently_grouped=v.groupby('topic').expected_gap_pp.mean()
        np.testing.assert_allclose(table.mean_gap_pp,independently_grouped,atol=1e-13,rtol=1e-14)
        means=independently_grouped.to_numpy(); n=len(means)
        np.testing.assert_allclose(row.expected_mean_gap_pp,sum(means)/n,atol=1e-13,rtol=1e-14)
        np.testing.assert_allclose(row.expected_median_gap_pp,(v.liberal_probability.median()-v.conservative_probability.median())*100*sign,atol=1e-13,rtol=1e-14)
        if row.task=='truth':
            signs=np.array(list(itertools.product([-1,1],repeat=n)),dtype=np.int8)
            independently_sorted=np.sort(np.array([sum(s*means)/n for s in signs]))
            np.testing.assert_allclose(independently_sorted,np.sort(saved[row.comparison+'__mean_null']),atol=1e-12,rtol=1e-13)
            exact_checked+=len(signs)
            masks=((np.arange(4096)[:,None]>>np.arange(n))&1).astype(bool)
        else:
            masks=np.random.default_rng(2026092521).integers(0,2,size=(99999,n),dtype=np.int8).astype(bool)
            independently_computed=np.zeros(len(masks))
            for j,m in enumerate(means): independently_computed+=np.where(masks[:,j],m,-m)/n
            np.testing.assert_allclose(independently_computed,saved[row.comparison+'__mean_null'],atol=1e-12,rtol=1e-13)
        for draw in np.unique(np.linspace(0,len(masks)-1,37,dtype=int)):
            swap=dict(zip(table.topic,masks[draw]))
            a=[]; b=[]
            for item in v.itertuples():
                l,c=item.liberal_probability,item.conservative_probability
                a.append(l if swap[item.topic] else c); b.append(c if swap[item.topic] else l)
            value=(np.median(a)-np.median(b))*100*sign
            np.testing.assert_allclose(value,saved[row.comparison+'__median_null'][draw],atol=1e-13,rtol=1e-14)
            median_checked+=1
        for stat in ['mean','median']:
            null=saved[row.comparison+'__'+stat+'_null']; obs=getattr(row,'expected_'+stat+'_gap_pp')
            extreme=np.count_nonzero(abs(null)>=abs(obs)-100*np.finfo(float).eps*abs(obs))
            p=extreme/len(null) if row.task=='truth' else (extreme+1)/(len(null)+1)
            assert extreme==getattr(row,stat+'_extreme_draws') and p==getattr(row,stat+'_p_two_sided')
        ix=np.random.default_rng(2026092522).integers(n,size=(99999,n))
        np.testing.assert_allclose(means[ix].mean(1),saved[row.comparison+'__mean_bootstrap'],atol=1e-12,rtol=1e-13)
        np.testing.assert_allclose(np.quantile(means[ix].mean(1),[.025,.975]),[row.mean_ci_low_pp,row.mean_ci_high_pp],atol=1e-12,rtol=1e-13)
    for stat in ['mean','median']:
        for label,subset in [('all_versions',result),('current',result[result.display!='historical_appendix']),('manuscript_linked',result[result.display!='adopted_appendix'])]:
            pv=subset[stat+'_p_two_sided'].to_numpy(); order=np.argsort(pv)
            expected=np.minimum(1,np.maximum.accumulate(pv[order]*np.arange(len(pv),0,-1)))
            np.testing.assert_allclose(expected,subset[stat+'_p_holm_'+label].to_numpy()[order],atol=1e-15,rtol=1e-14)
        significant=result[stat+'_p_holm_all_versions']<.05
        assert (significant==result[stat+'_significant']).all()
    # Match marginal medians directly to each figure's plotted quantile export.
    plotted_checks=0
    for display,path in [('adopted_appendix',BEST/'distributions.csv'),('main_figure',MAIN/'distribution_summary.csv'),('historical_appendix',OLD/'probe_distributions.csv')]:
        df=read(path)
        if display=='main_figure':
            df=df.rename(columns={'condition':'persona','expected_endorsing_side':'side'}); df['model']='llama31_8b'
        if 'position' in df: df=df[df.position=='template_last']
        for r in result[result.display==display].itertuples():
            q=df[(df.model==r.model)&(df.task==r.task)&(df.family==r.family)&(df.side==r.side)].set_index('persona')
            for persona in ['liberal','conservative']:
                np.testing.assert_allclose(q.loc[persona,'p50']*100,getattr(r,persona+'_median_percent'),atol=1e-11,rtol=1e-12)
                plotted_checks+=1
    report=dict(status='passed',paired_items_checked=item_checked,exact_truth_mean_null_values=exact_checked,
        independent_scalar_median_null_values=median_checked,plotted_median_checks=plotted_checks,comparisons=140,
        holm_families_independently_checked=6,source_and_output_hashes='passed',analysis_receipt_sha256=sha(R/'analysis_receipt.json'),code_sha256=sha(Path(__file__)))
    (R/'verification.json').write_text(json.dumps(report,indent=2)+'\n'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
