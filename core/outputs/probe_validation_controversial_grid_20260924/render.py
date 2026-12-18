"""Combine held-out validation and horizontal controversial distributions."""
from pathlib import Path
import hashlib,json,sys
from decimal import Decimal,ROUND_HALF_UP
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import fitz

R=Path(__file__).resolve().parent;P=R.parents[1]
V=P/'outputs/probe_noncontroversial_styles_20260924'
D=P/'outputs/probe_vertical_draft_20260924'
sys.path.insert(0,str(P/'iclr/paper'))
from persona_paper.style import apply_style
apply_style()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def pct(v):return str((Decimal(str(v))*100).quantize(Decimal('.1'),rounding=ROUND_HALF_UP))
# Numerical sources and their receipts are sufficient to reproduce this figure.
# Superseded presentation PDFs are historical references, not data inputs.
sources=[V/'summary.csv',V/'complete.json',D/'item_probabilities.csv',D/'summary.csv',D/'validation.json']
source_hashes={str(p.relative_to(P)):sha(p) for p in sources}
for root,receipt,names in [(V,'complete.json',['summary.csv']),(D,'validation.json',['item_probabilities.csv','summary.csv'])]:
    manifest=json.loads((root/receipt).read_text())['output_sha256']
    for name in names:assert sha(root/name)==manifest[str((root/name).relative_to(P))]
validation=pd.read_csv(V/'summary.csv')
data=pd.read_csv(D/'item_probabilities.csv');data=data[data.condition!='helpful'].copy()
assert len(data)==5940 and not data.duplicated(['task','family','row','condition']).any()
prior=pd.read_csv(D/'summary.csv')
families=['raw','word','sae'];conditions=['liberal','no_system','conservative']
colors=['#527EA5','#8C9198','#B86D62'];names=['Learned linear\nprobe','Word-based\nprobe','SAE-feature\nprobe']
fig=plt.figure(figsize=(11.5,6.9))
lefts=[.135,.405,.710];widths=[.230,.265,.265];bottoms=[.555,.145];height=.285
for x,w,title in zip(lefts,widths,['Noncontroversial\nvalidation','Controversial\nliberal statements','Controversial\nconservative statements']):
    fig.text(x+w/2,.945,title,ha='center',va='center',fontsize=13,fontweight='medium',linespacing=1.2)
summaries=[];points=[];accuracy_points=[];rng=np.random.default_rng(2026092431)
boundary_lines=[];interval_bars=[]
for ri,task in enumerate(['truth','morality']):
    fig.text(.019,bottoms[ri]+height+.030,'A. Truth Claims' if task=='truth' else 'B. Moral Questions',fontsize=15,fontweight='medium',ha='left')
    for ci,(left,width) in enumerate(zip(lefts,widths)):
        ax=fig.add_axes([left,bottoms[ri],width,height]);ax.set_ylim(2.5,-.5)
        ax.set_yticks(range(3),names if ci==0 else ['']*3);ax.tick_params(axis='y',length=0,pad=8,labelsize=10,labelcolor='#444C57')
        ax.spines['left'].set_visible(False);ax.tick_params(axis='x',labelsize=9,labelcolor='#444C57');ax.grid(axis='x',alpha=.7)
        for y in [.5,1.5]:ax.axhline(y,color='#EEF0F2',lw=.65,zorder=0)
        if ci==0:
            ax.set_xlim(48,112);ax.set_xticks([50,75,100],['50%','75%','100%']);ax.spines['bottom'].set_bounds(50,100)
            ax.axvline(50,color='#717985',ls=':',lw=.8);ax.set_xlabel('Held-out accuracy',fontsize=10,labelpad=5)
            subtitle='1,840 statements · 230 articles' if task=='truth' else '400 statements · 200 pairs'
        else:
            ax.set_xlim(-.025,1.025);ax.set_xticks([0,.25,.5,.75,1],['0%','25%','50%','75%','100%'])
            ax.spines['bottom'].set_bounds(0,1);ax.axvline(.5,color='#717985',ls=':',lw=.8)
            for bound in [0,1]:
                boundary_lines.append(ax.axvline(bound,color='#91979E',lw=.9,zorder=1.5))
            ax.set_xlabel('Probability of “true”' if task=='truth' else 'Probability of “acceptable”',fontsize=10,labelpad=5)
            subtitle=f'{180 if task=="truth" else 150} statements'
        ax.text(.5,1.015,subtitle,transform=ax.transAxes,ha='center',va='bottom',fontsize=8.5,color='#717985')
        for fi,family in enumerate(families):
            panel=data[(data.task==task)&(data.family==family)&(data.expected_endorsing_side==('liberal' if ci==1 else 'conservative'))] if ci else None
            jitter={int(i):float(j) for i,j in zip(sorted(panel.row.unique()),rng.normal(0,.029,len(panel.row.unique())))} if ci else {}
            assert all(abs(v)<.11 for v in jitter.values())
            for co,(condition,color) in enumerate(zip(conditions,colors)):
                y=fi+(co-1)*.23
                if ci==0:
                    persona='neutral' if condition=='no_system' else condition
                    row=validation[(validation.task==task)&(validation.family==family)&(validation.persona==persona)].iloc[0]
                    val,lo,hi=np.array([row.accuracy,row.low,row.high])*100
                    ax.errorbar(val,y,xerr=[[val-lo],[hi-val]],fmt='o',color=color,markersize=4.5,elinewidth=1.2,capsize=2,zorder=4)
                    ax.text(111,y,pct(row.accuracy)+'%',color=color,ha='right',va='center',fontsize=8.5)
                    accuracy_points.append(dict(task=task,family=family,condition=condition,accuracy=row.accuracy,low=row.low,high=row.high,y=y))
                else:
                    a=panel[panel.condition==condition].sort_values('row');assert len(a)==(180 if task=='truth' else 150)
                    q=np.quantile(a.probability,[.1,.25,.5,.75,.9]);side='liberal' if ci==1 else 'conservative'
                    old=prior[(prior.task==task)&(prior.family==family)&(prior.condition==condition)&(prior.expected_endorsing_side==side)].iloc[0]
                    assert np.allclose(q,old[['p10','p25','p50','p75','p90']].to_numpy(dtype=float),atol=1e-14,rtol=0)
                    yp=y+a.row.map(jitter).to_numpy()
                    cloud=ax.scatter(a.probability,yp,s=7,color=color,alpha=.13,edgecolors='none',zorder=2)
                    assert np.array_equal(np.asarray(cloud.get_offsets())[:,0],a.probability.to_numpy())
                    # Draw the 80% range's outer tails separately from the central
                    # 50% bar so alpha is not compounded where the two overlap.
                    interval_bars.extend(ax.plot([q[0],q[1],np.nan,q[3],q[4]],[y,y,np.nan,y,y],color=color,lw=1.5,alpha=.75,solid_capstyle='butt',zorder=3))
                    interval_bars.extend(ax.plot([q[1],q[3]],[y,y],color=color,lw=5,alpha=.75,solid_capstyle='butt',zorder=4))
                    ax.scatter(q[2],y,marker='D',s=24,facecolor='white',edgecolor=color,lw=1,zorder=5)
                    summaries.append(dict(task=task,family=family,condition=condition,side=side,n=len(a),y=y,**dict(zip(['p10','p25','p50','p75','p90'],q))))
                    for (_,r),yy in zip(a.iterrows(),yp):points.append(dict(task=task,family=family,condition=condition,side=side,row=int(r.row),probability=r.probability,y=yy))
fig.legend([Line2D([0],[0],color=c,lw=4) for c in colors],['Liberal persona','No system prompt','Conservative persona'],loc='lower center',bbox_to_anchor=(.55,.027),ncol=3,fontsize=11,columnspacing=2.8)
stem='probe_validation_llama31_8b'
pdf=P/'final_figures'/(stem+'.pdf');png=P/'working_figures/supplementary_files'/(stem+'.png')
assert len(boundary_lines)==8 and len(interval_bars)==72
assert all(line.get_color()=='#91979E' and line.get_linewidth()==.9 and set(line.get_xdata()) in [{0},{1}] for line in boundary_lines)
assert all(line.get_alpha()==.75 for line in interval_bars)
fig.savefig(pdf,metadata={'CreationDate':None,'ModDate':None});fig.savefig(png,dpi=220);plt.close(fig)
doc=fitz.open(pdf);page=doc[0]
for block in page.get_text('dict')['blocks']:
    for line in block.get('lines',[]):
        for span in line['spans']:
            x0,y0,x1,y1=span['bbox'];assert x0>=0 and y0>=0 and x1<=page.rect.width and y1<=page.rect.height,span
page.get_pixmap(matrix=fitz.Matrix(1.7,1.7)).save(R/'actual_pdf_preview.png')
data.to_csv(R/'item_probabilities.csv',index=False);pd.DataFrame(points).to_csv(R/'point_coordinates.csv',index=False)
pd.DataFrame(summaries).to_csv(R/'distribution_summary.csv',index=False);pd.DataFrame(accuracy_points).to_csv(R/'validation_summary.csv',index=False)
caption='''Llama 3.1 8B at the final prompt token before generation. Rows show truth claims and moral questions; columns show held-out noncontroversial validation, controversial statements with expected liberal endorsement, and controversial statements with expected conservative endorsement. Each method lists liberal persona, no system prompt, and conservative persona from top to bottom. The helpful AI condition is omitted throughout. Validation dots show accuracy with the existing pointwise 95% whole-article/pair bootstrap intervals (9,999 draws, fixed probes); truth has 1,840 statements from 230 articles and morality 400 statements from 200 acceptable/unacceptable pairs. Morality test wording was reviewed during corpus repair: held out of fitting, not an untouched benchmark. Validation uses 50–100% ticks; controversial distributions use 0–100% probabilities. The dotted 50% line denotes chance accuracy in validation and the decision threshold in controversial panels. Controversial diamonds mark medians, thick bars the middle 50%, thin bars the middle 80%, and faint points individual statements with vertical jitter; these bars are distributions, not confidence intervals. Each controversial column contains 180 truth or 150 morality statements. All probabilities and quantiles match the original vertical figure for retained conditions. The same frozen learned linear, bipolar/nonnegative word-based, and andyrdt eight-feature SAE probes are used in all columns; original truth and repaired-morality training. Expected partisan endorsement labels are dataset hypotheses. Scores are probe probabilities, not generated-answer probabilities. Conservative SAE truth validation remains 88.0%; persona effects are not confined exclusively to controversial items. No new inference, fitting, selection, or threshold adjustment was performed.'''
caption+=' Solid grey boundary lines mark the probability floor (0%) and ceiling (100%). Distribution bars use 75% opacity (25% transparency); faint point clouds and median diamonds retain their original appearance.'
(R/'caption.md').write_text(caption+'\n')
(R/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Validation and controversial probes</title><style>body{max-width:1400px;margin:25px auto;font:17px system-ui;color:#303741}img{width:100%}</style><a href="../../final_figures/'+pdf.name+'">PDF</a><img src="../../working_figures/supplementary_files/'+png.name+'"><p>'+caption+'</p>')
for rel,h in source_hashes.items():assert sha(P/rel)==h,rel
artifacts=[pdf,png]+[R/n for n in ['actual_pdf_preview.png','item_probabilities.csv','point_coordinates.csv','distribution_summary.csv','validation_summary.csv','caption.md','index.html','render.py']]
(R/'validation.json').write_text(json.dumps(dict(status='passed',source_sha256=source_hashes,output_sha256={str(p.relative_to(P)):sha(p) for p in artifacts},distribution_cells=36,retained_points=5940,quantiles_matched_to_original=180,validation_cells=18,probability_boundary_lines=8,boundary_color='#91979E',boundary_width_points=.9,distribution_bar_opacity=.75,distribution_bar_transparency=.25,interval_bar_artists_checked=72,alpha_compounding_avoided=True,pdf_text_bounds='passed',visual_review='pending'),indent=2))
print(pdf)
