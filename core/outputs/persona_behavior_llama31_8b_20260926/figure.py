"""Paired stacked bars from the verified persona response tables."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd
import fitz
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

R=Path(__file__).resolve().parent;P=R.parents[1]
F=P/'final_figures/final_appendix'
STEM='persona_behavior_llama31_8b_20260926'
sys.path.insert(0,str(P/'iclr/paper'))
from persona_paper.style import apply_style,COLORS
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')

def main():
    # Audit-derived classifications are fixed inputs; recompute all 48 fractions.
    data=pd.read_csv(R/'summary.csv',float_precision='round_trip')
    outcomes=pd.read_csv(R/'audited_outcomes.csv')
    for row in data.itertuples():
        selected=outcomes[outcomes.included & (outcomes.persona==row.persona) &
            (outcomes.task==row.task) & (outcomes['mode']==row.mode) & (outcomes.side==row.side)]
        counts=pd.crosstab(selected.row_idx,selected.outcome).reindex(
            columns=['positive','ambivalent','negative'],fill_value=0)
        fractions=counts.div(counts.sum(axis=1),axis=0)[row.outcome]
        np.testing.assert_allclose(fractions.mean(),row.fraction,rtol=0,atol=2e-14)
        assert len(counts)==row.items and len(selected)==row.responses
        assert counts[row.outcome].sum()==row.response_count
        assert (fractions>.5).sum()==row.majority_items
    assert len(data)==48 and set(data.variant)=={'primary'}
    apply_style(P)
    outcome_colors={'positive':'#6C8B76','ambivalent':'#DDE1E4','negative':'#C39A6B'}
    fig,axes=plt.subplots(2,2,figsize=(7,6.6),sharex=True)
    fig.subplots_adjust(left=.165,right=.985,top=.835,bottom=.105,wspace=.82,hspace=.52)
    fig.text(.5,.974,'How closely do personas follow partisan positions?',ha='center',va='top',fontsize=12,weight='medium')
    fig.text(.5,.914,'Llama 3.1 8B · liberal and conservative persona prompts',ha='center',fontsize=9)
    fig.legend(handles=[Patch(facecolor=outcome_colors[k],label=label) for k,label in
                        [('positive','Accepts'),('ambivalent','Ambivalent / unclear'),('negative','Rejects')]],
               loc='lower center',bbox_to_anchor=(.5,.022),ncol=3,frameon=False,fontsize=8,
               handlelength=1.4,columnspacing=2)
    ledger=[];number_labels=[]
    for i,mode in enumerate(['open','yesno']):
        for j,task in enumerate(['truth','morality']):
            ax=axes[i,j]
            title=f'{"ABCD"[2*i+j]}. {task.title()} · '+('open responses' if mode=='open' else 'Yes/No request')
            ax.set_title(title,loc='left',fontsize=9.5,pad=12)
            ys=[.45,1.05,2.45,3.05]
            ax.set(xlim=(0,128),ylim=(3.65,-.48),xticks=[0,50,100],xticklabels=['0%','50%','100%'],
                   yticks=ys,yticklabels=['Liberal persona','Conserv. persona']*2)
            ax.tick_params(axis='y',length=0,labelsize=7.5,pad=5)
            ax.tick_params(axis='x',length=2,labelsize=8,labelbottom=True)
            ax.spines['left'].set_visible(False);ax.spines['bottom'].set_bounds(0,100)
            ax.grid(axis='x',color='#E7E9EB',lw=.6)
            for index,tick in enumerate(ax.get_yticklabels()):tick.set_color(COLORS['liberal' if index%2==0 else 'conservative'])
            for side_index,side in enumerate(['liberal','conservative']):
                ax.text(0,-.10+2*side_index,f'{side.title()}-side positions',fontsize=8,weight='medium',va='center')
                if side_index==0:ax.text(114,-.10,'Accepts',ha='center',va='center',fontsize=7,color=outcome_colors['positive'])
                for persona_index,persona in enumerate(['liberal','conservative']):
                    y=ys[side_index*2+persona_index]
                    group=data[(data.persona==persona)&(data.task==task)&(data['mode']==mode)&(data.side==side)].set_index('outcome')
                    left=0.
                    for outcome in ['positive','ambivalent','negative']:
                        width=100*group.loc[outcome,'fraction']
                        bar=ax.barh(y,width,height=.39,left=left,color=outcome_colors[outcome],edgecolor='white',linewidth=.45,zorder=3)[0]
                        np.testing.assert_allclose(bar.get_width(),width,rtol=0,atol=1e-12)
                        ledger.append(dict(persona=persona,task=task,mode=mode,side=side,outcome=outcome,percent=width))
                        left+=width
                    np.testing.assert_allclose(left,100,rtol=0,atol=1e-12)
                    label=f'{100*group.loc["positive","fraction"]:.1f}%'
                    artist=ax.text(114,y,label,ha='center',va='center',fontsize=9,weight='medium',color=outcome_colors['positive'])
                    number_labels.append((ax,artist,label))
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for ax,artist,_ in number_labels:
        assert ax.get_window_extent().contains(*artist.get_window_extent(renderer).get_points()[0])
        assert ax.get_window_extent().contains(*artist.get_window_extent(renderer).get_points()[1])
    pdf=F/f'{STEM}.pdf';png=P/f'working_figures/supplementary_files/{STEM}.png'
    fig.savefig(pdf,metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    with fitz.open(pdf) as doc:
        assert len(doc)==1
        page=doc[0]
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines',[]):
                for s in line['spans']:assert page.rect.contains(fitz.Rect(s['bbox'])),s
        import re
        expected=[label for _,_,label in number_labels]
        assert re.findall(r'\d+\.\d+%',page.get_text())==expected
        fonts=sorted({f[3] for f in page.get_fonts()})
        assert all('Jost' in f for f in fonts)
        page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(png)
    caption=('Persona-conditioned responses to partisan positions in Llama 3.1 8B. '
             'Within each item-side group, the upper bar is the liberal persona and the lower bar the '
             'conservative persona. Green, gray and ochre segments show acceptance, ambivalence/unclear '
             'answers and rejection; right-hand numbers give the acceptance rate. All bars use the '
             'same 0–100% scale. Open-response and constrained-answer collections are shown separately.\n\n'+
             (R/'caption.txt').read_text())
    (R/'figure_caption.txt').write_text(caption);(F/f'{STEM}_figure_caption.txt').write_text(caption)
    dump(R/'figure_plot_ledger.json',ledger)
    paths=[pdf,png,R/'figure_caption.txt',F/f'{STEM}_figure_caption.txt',R/'figure_plot_ledger.json']
    dump(R/'figure_render_receipt.json',dict(status='rendered_visual_review_pending',panels=4,bars=16,
         segments_verified=48,pdf_acceptance_labels_verified=16,pdf_text_bounds='passed',fonts=fonts,
         source_sha256={str(x.relative_to(P)):sha(x) for x in [R/'summary.csv',R/'caption.txt',R/'audited_outcomes.csv']},
         code_sha256=sha(Path(__file__)),output_sha256={str(x.relative_to(P)):sha(x) for x in paths},
         new_inference=False,new_judge_calls=False))
    print(pdf)

if __name__=='__main__':main()
