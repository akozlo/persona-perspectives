"""Compact appendix figures sized to fit a manuscript page, from saved results."""
from pathlib import Path
import argparse,json,hashlib,sys
import numpy as np
import pandas as pd
import fitz
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import to_rgb, to_hex
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator

R=Path(__file__).resolve().parent;P=R.parents[1]
sys.path.insert(0,str(P/'iclr/paper'))
from persona_paper.style import apply_style,COLORS
from persona_paper.geometry_data import MODEL_LABELS,PERSONAS
MODELS=list(MODEL_LABELS);OUT=P/'final_figures/final_appendix';SUP=P/'working_figures/supplementary_files'
apply_style(P);plt.rcParams.update({'font.size':8,'xtick.labelsize':7,'ytick.labelsize':7})
C={**COLORS,'baseline':'#888888','neutral':'#8C9198','helpful':'#718B75'}
# Match the family/size palette in model_alignment_depth_20260925/combined/render.py.
MODEL_COLORS=dict(zip(MODELS,[c for key in ['liberal','conservative','morality','honesty']
                            for c in [COLORS[key],to_hex(.67*np.array(to_rgb(COLORS[key]))+.33)]]))
ARTIFACTS=[];COUNTS={};LEDGER=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def data(name):return pd.read_csv(R/(name+'.csv'),float_precision='round_trip')
def legend(fig,personas=('liberal','neutral','conservative'),y=.015):
    labels={'liberal':'Liberal persona','conservative':'Conservative persona','neutral':'No system prompt','baseline':'No system prompt'}
    fig.legend([Line2D([],[],color=C[p],lw=3) for p in personas],[labels[p] for p in personas],loc='lower center',bbox_to_anchor=(.55,y),ncol=3,frameon=False,fontsize=8)
def review_pdf(path):
    doc=fitz.open(path);pages=[]
    for i,page in enumerate(doc):
        if path.stem in ['word_geometry_all_models_20260925','top4_axis_alignments_all_models_20260925','alignment_spillovers_all_models_original_words_20260925']:
            assert page.rect.width<=7.01*72 and page.rect.height<=9.01*72, 'Figure exceeds manuscript-page target'
        for block in page.get_text('dict')['blocks']:
            for line in block.get('lines',[]):
                for span in line['spans']:
                    box=fitz.Rect(span['bbox'])
                    assert box.x0>=-.5 and box.y0>=-.5 and box.x1<=page.rect.width+.5 and box.y1<=page.rect.height+.5,(path.name,i,span)
        fonts=sorted({x[3] for x in page.get_fonts()});assert any('Jost' in f for f in fonts),fonts
        png=SUP/f'{path.stem}_page{i+1}.png';page.get_pixmap(matrix=fitz.Matrix(1.7,1.7),alpha=False).save(png)
        ARTIFACTS.append(png);pages.append(dict(page=i+1,preview=str(png.relative_to(P)),fonts=fonts,text_bounds='passed'))
    ARTIFACTS.append(path);COUNTS[path.name]=pages
def save(fig,stem):
    path=OUT/(stem+'.pdf');fig.savefig(path,metadata={'CreationDate':None,'ModDate':None});plt.close(fig);review_pdf(path)
def geometry():
    z=np.load(R/'word_coordinates.npz');rs=data('word_correlations')
    values=np.concatenate([z[m].reshape(-1,2) for m in MODELS]);lo=values.min(0);hi=values.max(0);pad=(hi-lo)*.015
    fig,axs=plt.subplots(8,4,figsize=(6.8,8.8),sharex=True,sharey=True)
    fig.subplots_adjust(left=.135,right=.985,top=.925,bottom=.065,hspace=.10,wspace=.09)
    titles=['No system prompt','Helpful AI prompt','Liberal persona','Conservative persona']
    for i,m in enumerate(MODELS):
        for j,p in enumerate(PERSONAS):
            ax=axs[i,j];xy=z[m][j];r=rs[(rs.model==m)&(rs.persona==p)].r.iloc[0]
            cloud=ax.scatter(xy[:,0],xy[:,1],s=2.5,alpha=.065,color=C[p],edgecolors='none',rasterized=True)
            np.testing.assert_array_equal(cloud.get_offsets(),xy)
            ax.axhline(0,color='#C5C9CD',lw=.45,zorder=0);ax.axvline(0,color='#C5C9CD',lw=.45,zorder=0)
            ax.set(xlim=(lo[0]-pad[0],hi[0]+pad[0]),ylim=(lo[1]-pad[1],hi[1]+pad[1]))
            ax.text(.02 if p=='liberal' else .98,.96,f'r = {r:.3f}',transform=ax.transAxes,ha='left' if p=='liberal' else 'right',va='top',fontsize=7,color=C[p])
            ax.set_xticks([-.3,0,.3]);ax.yaxis.set_major_locator(MaxNLocator(3));ax.tick_params(length=2,pad=2)
            if i==0:ax.set_title(titles[j],fontsize=8,color=C[p],pad=6)
            assert ((xy>=lo-pad)&(xy<=hi+pad)).all(), 'Projection limits clip source coordinates'
            LEDGER.append(dict(figure='word_geometry',model=m,persona=p,points=len(xy),r=r))
        box=axs[i,0].get_position();mid=(box.y0+box.y1)/2
        fig.text(.045,mid,MODEL_LABELS[m],fontsize=8,rotation=90,rotation_mode='anchor',ha='center',va='center')
        fig.text(.068,mid,f'Block {int(z[m+"_layer"])}',fontsize=6.5,rotation=90,rotation_mode='anchor',ha='center',va='center')
    fig.text(.5,.985,'Political and evaluative word geometry across models',ha='center',va='top',fontsize=11,weight='medium')
    fig.text(.5,.957,'9,493 common words per panel · original axes · shared coordinate scales',ha='center',fontsize=7,color=C['muted'])
    fig.text(.56,.018,'Projection on liberal–conservative  (positive = liberal)',ha='center',fontsize=8)
    fig.text(.015,.50,'Projection on good–bad  (positive = good)',rotation=90,ha='center',va='center',fontsize=8)
    margin_points=(np.array([ax.bbox.width,ax.bbox.height])*pad/(hi-lo+2*pad)*72/fig.dpi)
    assert (margin_points>np.sqrt(2.5)/2).all(), 'Boundary marker disks could be clipped'
    (R/'geometry_display_bounds.json').write_text(json.dumps(dict(data_min=lo.tolist(),data_max=hi.tolist(),limits_min=(lo-pad).tolist(),limits_max=(hi+pad).tolist(),padding_fraction=.015,point_count=len(values),clipped_points=0,minimum_margin_points=margin_points.tolist(),marker_radius_points=float(np.sqrt(2.5)/2),previous_padding_fraction=.04),indent=2)+'\n')
    save(fig,'word_geometry_all_models_20260925')

def axis_relationships():
    d=data('axis_relationships');path=OUT/'top4_axis_alignments_all_models_20260925.pdf'
    with PdfPages(path,metadata={'CreationDate':None,'ModDate':None}) as pdf:
        for page in range(2):
            fig,axs=plt.subplots(4,4,figsize=(7,8.2),sharex=True)
            fig.subplots_adjust(left=.16,right=.985,bottom=.075,top=.89,hspace=.48,wspace=.75)
            fig.text(.5,.976,'Most changed axis relationships across models',ha='center',fontsize=11,weight='medium')
            fig.text(.5,.95,'Four axes per model; five largest liberal–conservative changes per axis',ha='center',fontsize=7,color=C['muted'])
            for i,m in enumerate(MODELS[page*4:(page+1)*4]):
                for j in range(4):
                    ax=axs[i,j];a=d[(d.model==m)&(d.focal_rank==j+1)];b=a[a.persona=='liberal'].sort_values('partner_rank')
                    for p,offset in [('liberal',-.20),('baseline',0),('conservative',.20)]:
                        vals=a[a.persona==p].sort_values('partner_rank').cosine.to_numpy();ys=np.arange(5)+offset
                        bars=ax.barh(ys,vals,height=.18,color=C[p],zorder=3)
                        np.testing.assert_array_equal([bar.get_width() for bar in bars],vals)
                        for row,v in zip(b.itertuples(),vals):LEDGER.append(dict(figure='axis_relationships',model=m,persona=p,focal=row.focal_axis,partner=row.partner_axis,value=v))
                    ax.set(ylim=(4.55,-.55),xlim=(-1,1),yticks=range(5),yticklabels=[s.replace('-','–\n',1) for s in b.partner_axis],xticks=[-1,-.5,0,.5,1],xticklabels=['−1','−0.5','0','0.5','1'])
                    ax.tick_params(axis='y',length=0,pad=3,labelsize=7.2);ax.tick_params(axis='x',length=3,labelbottom=True,labelsize=6.8,pad=2)
                    ax.set_title(f'{j+1}. '+a.focal_axis.iloc[0].replace('-','–\n',1),loc='left',fontsize=8,pad=5)
                    ax.set_axisbelow(True);ax.axvline(0,color='#89929C',lw=.7,zorder=2);ax.grid(axis='x',color='#D8DDE2',lw=.5);ax.spines['left'].set_visible(False)
                    if i==3:ax.set_xlabel('Cosine similarity',fontsize=8)
                box=axs[i,0].get_position();mid=(box.y0+box.y1)/2
                fig.text(.021,mid,MODEL_LABELS[m],fontsize=8.5,weight='medium',rotation=90,rotation_mode='anchor',ha='center',va='center')
                fig.text(.047,mid,f'Block {int(a.layer.iloc[0])}',fontsize=7,rotation=90,rotation_mode='anchor',ha='center',va='center')
            legend(fig,('liberal','baseline','conservative'),y=.004);pdf.savefig(fig);plt.close(fig)
    review_pdf(path)

def steering():
    levels=data('spillover_levels');edges=data('spillover_edges');s=data('spillover_summary').set_index('model')
    fig=plt.figure(figsize=(7,6.6))
    left=fig.add_gridspec(2,2,left=.075,right=.475,bottom=.17,top=.83,hspace=.42,wspace=.28)
    grid=fig.add_gridspec(4,2,left=.59,right=.975,bottom=.13,top=.83,hspace=.48,wspace=.36)
    for family_idx,family in enumerate(['Llama 3.1','Ministral 3','Qwen3','Gemma 3']):
        ax=fig.add_subplot(left[family_idx//2,family_idx%2])
        family_models=MODELS[2*family_idx:2*family_idx+2]
        for size_idx,m in enumerate(family_models):
            for persona in ['liberal','conservative']:
                vals=np.array([levels[(levels.model==m)&(levels.persona==persona)&(levels.geometry==g)].r.iloc[0] for g in ['Opposite','Helpful','Matched']])
                line,=ax.plot(range(3),vals,color=C[persona],ls='-' if size_idx==0 else '--',marker='o' if size_idx==0 else 's',ms=3.5,lw=1.25,markerfacecolor=C[persona] if size_idx==0 else 'white')
                np.testing.assert_array_equal(line.get_ydata(),vals)
                for geometry,value in zip(['Opposite','Helpful','Matched'],vals):LEDGER.append(dict(figure='spillover_levels',model=m,persona=persona,geometry=geometry,value=value))
        ax.set(xlim=(-.15,2.15),ylim=(0,1),xticks=range(3),xticklabels=['Opposite\npolitical','Helpful','Persona-\nmatched'],yticks=np.linspace(0,1,6))
        ax.set_title(family,loc='left',fontsize=9,pad=5);ax.grid(axis='y');ax.tick_params(length=3,labelsize=6.5)
        if family_idx%2==0:ax.set_ylabel('Pearson correlation',fontsize=8)
        handles=[Line2D([],[],color=C['ink'],ls='-' if j==0 else '--',marker='o' if j==0 else 's',ms=3.5,markerfacecolor=C['ink'] if j==0 else 'white',lw=1.25,label=MODEL_LABELS[m].split()[-1]) for j,m in enumerate(family_models)]
        ax.legend(handles=handles,loc='lower right',fontsize=6.5,ncol=2,frameon=False,handlelength=1.2,columnspacing=.7)
    fig.legend([Line2D([],[],color=C[p],lw=2) for p in ['liberal','conservative']],['Liberal persona','Conservative persona'],loc='lower center',bbox_to_anchor=(.275,.055),ncol=2,frameon=False,fontsize=7,handlelength=1.4,columnspacing=1)
    fig.text(.275,.875,'A. Alignment–spillover correlations',ha='center',fontsize=9,weight='medium')
    extent=max(abs(edges.delta_cosine.min()),abs(edges.delta_cosine.max()))*1.05
    for i,m in enumerate(MODELS):
        a=fig.add_subplot(grid[i//2,i%2]);e=edges[edges.model==m];x=e.delta_cosine.to_numpy();y=e.delta_spillover.to_numpy()
        a.scatter(x,y,s=5,alpha=.30,color=MODEL_COLORS[m],edgecolors='none',rasterized=True)
        slope,intercept=np.polyfit(x,y,1);xx=np.array([x.min(),x.max()]);a.plot(xx,slope*xx+intercept,color=MODEL_COLORS[m],lw=1)
        a.axhline(0,color='#C5C9CD',lw=.45,zorder=0);a.axvline(0,color='#C5C9CD',lw=.45,zorder=0)
        lim=max(abs(y.min()),abs(y.max()))*1.08;a.set(xlim=(-extent,extent),ylim=(-lim,lim))
        a.set_title(MODEL_LABELS[m],loc='left',fontsize=8,pad=3);a.text(.04,.94,f'r = {s.loc[m,"r"]:.3f}',transform=a.transAxes,va='top',fontsize=7)
        a.xaxis.set_major_locator(MaxNLocator(3));a.yaxis.set_major_locator(MaxNLocator(3));a.tick_params(pad=2,length=2,labelsize=6.5)
        if i<6:a.tick_params(labelbottom=False)
        if i%2==0:a.set_ylabel('Δ spillover',fontsize=8)
        if i>=6:a.set_xlabel('Δ cosine similarity',fontsize=8)
        LEDGER.append(dict(figure='spillovers',model=m,points=len(e),r=s.loc[m,'r']))
    fig.text(.79,.875,'B. Liberal − conservative changes',ha='center',fontsize=9,weight='medium')
    fig.text(.5,.973,'Axis alignments and steering spillovers across models',ha='center',fontsize=11,weight='medium')
    fig.text(.5,.941,'Original 1,000-word steering sample — includes generated additions; not common-word restricted',ha='center',fontsize=7,color=C['ink'])
    fig.text(.5,.02,'All 1,056 directed pairs · ±0.33 norm dose · Δ spillover in pole log-odds · model-specific y scales',ha='center',fontsize=7,color=C['muted'])
    save(fig,'alignment_spillovers_all_models_original_words_20260925')

def interval(ax,row,y,color,metric='probability'):
    q=np.array([row[f'p{x}'] for x in [10,25,50,75,90]])
    ax.plot([q[0],q[1],np.nan,q[3],q[4]],[y,y,np.nan,y,y],color=color,lw=1.2,alpha=.75)
    ax.plot([q[1],q[3]],[y,y],color=color,lw=4.5,alpha=.75,solid_capstyle='butt')
    ax.scatter(q[2],y,s=17,marker='D',facecolor='white',edgecolor=color,lw=.8,zorder=5)
    return q

def probe_validation():
    acc=data('probe_accuracy');dist=data('probe_distributions');items=data('probe_items');path=OUT/'probe_validation_all_models_20260925.pdf'
    with PdfPages(path,metadata={'CreationDate':None,'ModDate':None}) as pdf:
        for task,title in [('truth','Truth claims'),('morality','Moral questions')]:
            fig,axs=plt.subplots(8,3,figsize=(9,12.2),sharex='col',sharey=True)
            fig.subplots_adjust(left=.225,right=.98,bottom=.065,top=.9,wspace=.22,hspace=.32)
            fig.text(.5,.978,title+' · validation and partisan probe distributions',ha='center',fontsize=13,weight='medium')
            n='1,840 held-out statements / 230 articles; 180 controversial statements per side' if task=='truth' else '400 held-out statements / 200 pairs; 150 controversial statements per side'
            fig.text(.5,.952,n,ha='center',fontsize=8,color=C['muted'])
            for j,t in enumerate(['Noncontroversial\nvalidation','Controversial\nliberal statements','Controversial\nconservative statements']):axs[0,j].set_title(t,fontsize=10,pad=11)
            for i,m in enumerate(MODELS):
                for j in range(3):
                    ax=axs[i,j];ax.set(ylim=(1.5,-.5),xlim=(-.025,1.025),yticks=[0,1],yticklabels=['Linear','Word'],xticks=[0,.5,1],xticklabels=['0%','50%','100%'])
                    ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0,labelsize=8);ax.grid(axis='x');ax.axvline(.5,color='#8C9198',ls=':',lw=.6)
                    for fi,f in enumerate(['raw','word']):
                        for pi,p in enumerate(['liberal','neutral','conservative']):
                            y=fi+(pi-1)*.22
                            if j==0:
                                r=acc[(acc.model==m)&(acc.task==task)&(acc.family==f)&(acc.persona==p)].iloc[0]
                                ax.errorbar(r.accuracy,y,xerr=[[r.accuracy-r.low],[r.high-r.accuracy]],fmt='o',color=C[p],ms=3,capsize=1.5,lw=1)
                                LEDGER.append(dict(figure='probe_validation',model=m,task=task,family=f,persona=p,value=r.accuracy,low=r.low,high=r.high))
                            else:
                                side='liberal' if j==1 else 'conservative';r=dist[(dist.model==m)&(dist.task==task)&(dist.family==f)&(dist.persona==p)&(dist.side==side)].iloc[0]
                                a=items[(items.model==m)&(items.task==task)&(items.family==f)&(items.persona==p)&(items.side==side)&(items.position=='template_last')].sort_values('row')
                                jitter=np.random.default_rng(20260925).uniform(-.035,.035,len(a));ax.scatter(a.probability,y+jitter,s=2,alpha=.10,color=C[p],edgecolors='none',rasterized=True)
                                q=interval(ax,r,y,C[p]);LEDGER.append(dict(figure='probe_distribution',model=m,task=task,family=f,persona=p,side=side,quantiles=q.tolist(),points=len(a)))
                    if j:ax.axvline(0,color='#91979E',lw=.55);ax.axvline(1,color='#91979E',lw=.55)
                    if i==7:ax.set_xlabel('Held-out accuracy' if j==0 else 'Probability of '+('“true”' if task=='truth' else '“acceptable”'),fontsize=8)
                b=axs[i,0].get_position();fig.text(.015,(b.y0+b.y1)/2,MODEL_LABELS[m],fontsize=9,va='center')
            legend(fig,y=.006);pdf.savefig(fig);plt.close(fig)
    review_pdf(path)

def probe_effects():
    d=data('probe_effects');ratios=d[d.metric=='ratio'];lo=min(-1,np.floor(np.log10(ratios.p10.min())));hi=max(1,np.ceil(np.log10(ratios.p90.max())))
    # Center exponent ticks on the neutral ratio1; appending0 to a grid anchored
    # at lo previously placed0.1x immediately beside1x and overlapped the labels.
    stride=max(1,int(np.ceil((hi-lo)/4)))
    ticks=np.arange(int(np.ceil(lo/stride))*stride,hi+1,stride).astype(int)
    fig,axs=plt.subplots(8,4,figsize=(11,12),sharex='col',sharey=True)
    fig.subplots_adjust(left=.18,right=.985,top=.92,bottom=.085,hspace=.30,wspace=.20)
    for j,title in enumerate(['Truth · additive','Truth · multiplicative','Morality · additive','Morality · multiplicative']):axs[0,j].set_title(title,fontsize=10,pad=12)
    for i,m in enumerate(MODELS):
        for j in range(4):
            task='truth' if j<2 else 'morality';metric='probability_pp' if j%2==0 else 'ratio';ax=axs[i,j]
            ax.set(ylim=(1.5,-.5),yticks=[0,1],yticklabels=['Linear','Word']);ax.tick_params(axis='y',length=0,labelsize=8);ax.spines['left'].set_visible(False);ax.grid(axis='x')
            if metric=='ratio':
                ax.set_xscale('log');ax.set_xlim(10.**lo,10.**hi);ax.set_xticks(10.**ticks,[f'10^{t}' if t not in [-1,0,1] else {-1:'0.1×',0:'1×',1:'10×'}[t] for t in ticks]);ax.minorticks_off();ax.axvline(1,color='#8C9198',ls=':',lw=.7)
            else:ax.set(xlim=(-105,105),xticks=[-100,0,100]);ax.axvline(0,color='#8C9198',ls=':',lw=.7)
            for fi,f in enumerate(['raw','word']):
                for p,offset in [('liberal',-.17),('conservative',.17)]:
                    r=d[(d.model==m)&(d.task==task)&(d.family==f)&(d.persona==p)&(d.metric==metric)].iloc[0]
                    q=interval(ax,r,fi+offset,C[p]);LEDGER.append(dict(figure='probe_effects',model=m,task=task,family=f,persona=p,metric=metric,quantiles=q.tolist()))
            if i==7:ax.set_xlabel('Percentage-point change' if metric=='probability_pp' else 'Probability ratio (log scale)',fontsize=8)
        b=axs[i,0].get_position();fig.text(.013,(b.y0+b.y1)/2,MODEL_LABELS[m],fontsize=9,va='center')
    fig.text(.5,.978,'Partisan changes in probe-assigned probability',ha='center',fontsize=14,weight='medium')
    fig.text(.5,.955,'Statement-end token · each persona relative to no system prompt · diamonds: medians; bars: middle 50% / 80%',ha='center',fontsize=8,color=C['muted'])
    legend(fig,('liberal','conservative'),y=.024)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for j in [1,3]:
        boxes=[label.get_window_extent(renderer) for label in axs[-1,j].get_xticklabels()]
        assert all(left.x1+2<right.x0 for left,right in zip(boxes,boxes[1:])), 'Ratio tick labels overlap'
    save(fig,'probe_effects_statement_end_all_models_20260925')

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--figures',nargs='+',choices=['geometry','axis_relationships','steering','probe_validation','probe_effects'],default=['geometry','axis_relationships','steering','probe_validation','probe_effects']);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);SUP.mkdir(parents=True,exist_ok=True)
    for name in args.figures:globals()[name]();print('RENDERED',name,flush=True)
    suffix='_'.join(args.figures)
    (R/f'plot_ledger_{suffix}.json').write_text(json.dumps(LEDGER,indent=2)+'\n')
    (R/f'render_receipt_{suffix}.json').write_text(json.dumps(dict(status='numeric_complete_visual_review_pending',pages=COUNTS,plot_records=len(LEDGER),code_sha256=sha(Path(__file__)),output_sha256={str(p.relative_to(P)):sha(p) for p in ARTIFACTS}),indent=2)+'\n')
if __name__=='__main__':main()
