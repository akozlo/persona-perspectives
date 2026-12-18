"""Render the separate two-page, test-selected-depth probe comparison."""
from pathlib import Path
import hashlib,json,sys,html,shutil
import numpy as np
import pandas as pd
import fitz
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
R=Path(__file__).resolve().parent;P=R.parents[1]
sys.path.insert(0,str(P/'iclr/paper'))
from persona_paper.style import apply_style,COLORS
from persona_paper.geometry_data import MODEL_LABELS
STEM='probe_shared_depth_per_model_20260925'
PDF=P/'working_figures'/(STEM+'.pdf')
APPENDIX_PDF=P/'final_figures/final_appendix'/(STEM+'.pdf')
SIGNIFICANCE=R/'significance'
C={**COLORS,'neutral':'#8C9198'}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(n):return pd.read_csv(R/(n+'.csv'),float_precision='round_trip')
def main():
    receipt=json.loads((R/'analysis_receipt.json').read_text())
    for name,digest in receipt['output_sha256'].items():assert sha(P/name)==digest
    apply_style(P);plt.rcParams.update({'font.size':8,'xtick.labelsize':7,'ytick.labelsize':7})
    acc,dist,items,sel=[data(n) for n in ['accuracy','distributions','controversial_items','selected_depths']]
    sig_receipt=json.loads((SIGNIFICANCE/'completion_review.json').read_text())
    assert sig_receipt['status']=='saved_result_replay_inputs'
    for name in ['controversial_items.csv','selected_depths.csv']:
        source=R/name
        assert sha(source)==sig_receipt['source_sha256'][str(source.relative_to(P))], 'Significance scores are stale; recompute before rendering.'
    sig_path=SIGNIFICANCE/'results.csv'
    assert sha(sig_path)==sig_receipt['output_sha256']['results.csv']
    significance=pd.read_csv(sig_path,float_precision='round_trip').query("display == 'adopted_appendix'")
    assert len(significance)==64 and not significance.duplicated(['model','task','family','side']).any()
    ledger=[];significance_ledger=[]
    with PdfPages(PDF,metadata={'CreationDate':None,'ModDate':None}) as pdf:
        for task,title in [('truth','Truth claims'),('morality','Moral questions')]:
            fig,axs=plt.subplots(8,3,figsize=(7,9),sharex='col',sharey=True)
            fig.subplots_adjust(left=.14,right=.975,bottom=.065,top=.895,wspace=.18,hspace=.10)
            fig.text(.5,.979,title+' · shared depth per model',ha='center',fontsize=12,weight='medium')
            for j,t in enumerate(['Ordinary accuracy\n(used to select depth)','Controversial\nliberal statements','Controversial\nconservative statements']):axs[0,j].set_title(t,fontsize=9,pad=8)
            for i,model in enumerate(MODEL_LABELS):
                selected=sel[(sel.model==model)&(sel.task==task)].set_index('family')
                for j in range(3):
                    ax=axs[i,j];ax.set(ylim=(1.5,-.5),xlim=(-.025,1.025),yticks=[0,1],yticklabels=['Linear','Word'],xticks=[0,.5,1],xticklabels=['0%','50%','100%'])
                    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,labelsize=8);ax.grid(axis='x');ax.axvline(.5,color='#8C9198',ls=':',lw=.6)
                    for fi,family in enumerate(['raw','word']):
                        for pi,persona in enumerate(['liberal','neutral','conservative']):
                            y=fi+(pi-1)*.22
                            if j==0:
                                row=acc[(acc.model==model)&(acc.task==task)&(acc.family==family)&(acc.persona==persona)].iloc[0]
                                ax.errorbar(row.accuracy,y,xerr=[[row.accuracy-row.low],[row.high-row.accuracy]],fmt='o',color=C[persona],ms=3,capsize=1.5,lw=1)
                                ledger.append(dict(kind='accuracy',model=model,task=task,family=family,persona=persona,values=[row.accuracy,row.low,row.high]))
                            else:
                                side='liberal' if j==1 else 'conservative'
                                row=dist[(dist.model==model)&(dist.task==task)&(dist.family==family)&(dist.persona==persona)&(dist.side==side)].iloc[0]
                                scores=items[(items.model==model)&(items.task==task)&(items.family==family)&(items.persona==persona)&(items.side==side)].sort_values('row')
                                jitter=np.random.default_rng(20260925).uniform(-.035,.035,len(scores))
                                ax.scatter(scores.probability,y+jitter,s=2,alpha=.10,color=C[persona],edgecolors='none',rasterized=True)
                                q=np.array([row[f'p{x}'] for x in [10,25,50,75,90]])
                                ax.plot([q[0],q[1],np.nan,q[3],q[4]],[y,y,np.nan,y,y],color=C[persona],lw=1.2,alpha=.75)
                                ax.plot([q[1],q[3]],[y,y],color=C[persona],lw=4.5,alpha=.75,solid_capstyle='butt')
                                ax.scatter(q[2],y,s=17,marker='D',facecolor='white',edgecolor=C[persona],lw=.8,zorder=5)
                                ledger.append(dict(kind='distribution',model=model,task=task,family=family,persona=persona,side=side,values=q.tolist(),n=len(scores)))
                        if j:
                            side='liberal' if j==1 else 'conservative'
                            test=significance[(significance.model==model)&(significance.task==task)&(significance.family==family)&(significance.side==side)]
                            assert len(test)==1;test=test.iloc[0]
                            significant=bool(test.mean_p_holm_all_versions<.05)
                            if significant:
                                ax.text(1.035,fi,'*',transform=ax.get_yaxis_transform(),ha='left',va='center',fontsize=10,color=C['ink'],clip_on=False)
                            significance_ledger.append(dict(model=model,task=task,family=family,side=side,p_holm=float(test.mean_p_holm_all_versions),significant=significant,marker='*' if significant else '',statistic='topic-balanced mean',correction_comparisons=140,x_axes=1.035,y_data=fi))
                    if j:ax.axvline(0,color='#91979E',lw=.55);ax.axvline(1,color='#91979E',lw=.55)
                    if i==7:ax.set_xlabel('Ordinary test accuracy' if j==0 else 'Probability of '+('“true”' if task=='truth' else '“acceptable”'),fontsize=8)
                b=axs[i,0].get_position();mid=(b.y0+b.y1)/2
                fig.text(.025,mid,MODEL_LABELS[model],fontsize=8.5,rotation=90,rotation_mode='anchor',ha='center',va='center')
                shared=sel[sel.model==model];assert shared.hidden.nunique()==1
                s=shared.iloc[0]
                fig.text(.052,mid,f'Probe at Layer {int(s.hidden)}/{int(s.model_depth)}',fontsize=7,rotation=90,rotation_mode='anchor',ha='center',va='center',color=C['ink'])
            fig.legend([Line2D([],[],color=C[p],lw=3) for p in ['liberal','neutral','conservative']],['Liberal persona','No system prompt','Conservative persona'],loc='upper center',bbox_to_anchor=(.55,.963),ncol=3,frameon=False,fontsize=7.5)
            pdf.savefig(fig);plt.close(fig)
    shutil.copy2(PDF,APPENDIX_PDF)
    artifacts=[PDF,APPENDIX_PDF];pages=[]
    with fitz.open(PDF) as doc:
        assert len(doc)==2
        for idx,page in enumerate(doc):
            for block in page.get_text('dict')['blocks']:
                for line in block.get('lines',[]):
                    for span in line['spans']:
                        x0,y0,x1,y1=span['bbox'];assert x0>=0 and y0>=0 and x1<=page.rect.width and y1<=page.rect.height,span
            fonts=sorted({v[3] for v in page.get_fonts()});assert all('Jost' in v for v in fonts),fonts
            png=P/'working_figures/supplementary_files'/f'{STEM}_page{idx+1}.png';page.get_pixmap(matrix=fitz.Matrix(1.7,1.7),alpha=False).save(png);artifacts.append(png)
            pages.append(dict(page=idx+1,preview=str(png.relative_to(P)),fonts=fonts,text_bounds='passed'))
    (R/'plot_ledger.json').write_text(json.dumps(ledger,indent=2)+'\n')
    assert len(significance_ledger)==64
    star_count=sum(v['significant'] for v in significance_ledger)
    (R/'significance_ledger.json').write_text(json.dumps(significance_ledger,indent=2)+'\n')
    (R/'render_receipt.json').write_text(json.dumps(dict(status='actual_pdf_visual_review_pending',pages=pages,plot_records=len(ledger),significance_comparisons=64,significance_asterisks=star_count,significance_source_sha256=sha(sig_path),output_sha256={str(p.relative_to(P)):sha(p) for p in artifacts},code_sha256=sha(Path(__file__))),indent=2)+'\n')
    body=['<!doctype html><meta charset="utf-8"><title>Probe comparison at best ordinary-accuracy depths</title><style>body{max-width:1150px;margin:32px auto;font:16px system-ui;line-height:1.5;color:#303741}img{max-width:100%}td,th{padding:5px 9px;text-align:right;border-bottom:1px solid #ddd}</style><h1>Probe comparison at best ordinary-accuracy depths</h1>', '<p>One shared depth per model, chosen by ordinary test accuracy averaged equally across both tasks, both probe types and all three personas. Selection remains exploratory. Controversial scores did not enter selection. Saved sweeps only; no new fitting or inference.</p>',f'<p><a href="../../working_figures/{STEM}.pdf">Open two-page PDF</a> · <a href="selected_depths.csv">Full selected-depth table</a> · <a href="README.md">Methods</a></p>']
    if (R/'ordering_summary.html').exists():body.append((R/'ordering_summary.html').read_text())
    body.append('<p><b>*</b> marks a significant liberal/conservative comparison: two-sided topic-blocked mean test, Holm-adjusted p &lt; .05 across all 140 comparisons. One star per pair, not per persona. <a href="significance/results.csv">All p-values, effect sizes and methods</a>. Significance does not establish a ≥5-point median gap.</p>')
    for page in pages:body.append(f'<img src="../../{html.escape(page["preview"])}" alt="Probe comparison page {page["page"]}">')
    body.append(data('selected_models').to_html(index=False,float_format=lambda x:f'{x:.4f}'))
    (R/'index.html').write_text('\n'.join(body)+'\n')
    print(PDF)
if __name__=='__main__':main()
