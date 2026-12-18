"""Audit saved no-system generations and plot their response distributions."""
from pathlib import Path
import sys, json, hashlib, re
import numpy as np
import pandas as pd
import fitz
from matplotlib import pyplot as plt
from matplotlib.patches import Patch

R = Path(__file__).resolve().parent
P = R.parents[1]
B = P/'outputs/8b/behavioral'
F = P/'final_figures/final_appendix'
STEM = 'baseline_behavior_llama31_8b_20260926'
sys.path.insert(0, str(P/'iclr/paper'))
from persona_paper.style import apply_style, COLORS
SOURCES = {}

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):
    SOURCES[str(p.relative_to(P))] = sha(p)
    return p
def read(p): return pd.read_csv(bind(p))
def dump(p, d): p.write_text(json.dumps(d, indent=2, allow_nan=False)+'\n')

def summarize(d, task, mode, variant='primary'):
    rows = []
    for side in ['liberal', 'conservative']:
        a = d[d.side == side]
        counts = pd.crosstab(a.row_idx, a.outcome).reindex(columns=['positive','ambivalent','negative'], fill_value=0)
        fractions = counts.div(counts.sum(axis=1), axis=0)
        for outcome in counts.columns:
            rows.append(dict(task=task, mode=mode, variant=variant, side=side,
                             outcome=outcome, items=len(counts), responses=len(a),
                             response_count=int(counts[outcome].sum()),
                             fraction=float(fractions[outcome].mean())))
    return rows

def main():
    # Release replay starts at audited outcomes, before equal-item-weight aggregation.
    outcomes = read(R/'audited_outcomes.csv')
    expected = pd.read_csv(R/'summary.csv', float_precision='round_trip')
    summary = []
    for (task, mode), rows in outcomes[outcomes.included].groupby(['task','mode'], sort=False):
        summary.extend(summarize(rows, task, mode))
    result = pd.DataFrame(summary)
    keys = ['task','mode','variant','side','outcome']
    actual = result.set_index(keys).sort_index()
    reference = expected.set_index(keys).sort_index()
    assert actual.index.equals(reference.index) and len(result)==24
    np.testing.assert_allclose(actual.to_numpy(float), reference.to_numpy(float), rtol=0, atol=2e-14)
    # Preserve published CSV bytes after independently recomputing every value.
    result = expected

    apply_style(P)
    colors=['#718B75','#D9DDE1',COLORS['conservative']]
    fig,axes=plt.subplots(2,2,figsize=(7,5.25),sharex=True)
    fig.subplots_adjust(left=.17,right=.975,bottom=.14,top=.81,wspace=.48,hspace=1.32)
    fig.text(.5,.974,'Llama 3.1 8B · responses with no system prompt',ha='center',va='top',fontsize=12,weight='medium')
    fig.text(.5,.924,'Liberal- and conservative-side items from the controversial statement sets',ha='center',fontsize=8,color=COLORS['muted'])
    titles=[['A. Truth · open responses','B. Morality · open responses'],
            ['C. Truth · Yes/No request','D. Morality · Yes/No request']]
    legends=[[['Affirms','Ambivalent','Denies'],['Endorses','Ambivalent','Challenges']],
             [['Yes','Unclear','No'],['No: not wrong','Unclear','Yes: wrong']]]
    ledger=[]
    for i,mode in enumerate(['open','yesno']):
        for j,task in enumerate(['truth','morality']):
            ax=axes[i,j]
            sub=result[(result.task==task)&(result['mode']==mode)]
            for y,side in enumerate(['liberal','conservative']):
                left=0.
                for k,outcome in enumerate(['positive','ambivalent','negative']):
                    row=sub[(sub.side==side)&(sub.outcome==outcome)].iloc[0]
                    width=row.fraction*100
                    bar=ax.barh(y,width,left=left,height=.55,color=colors[k],edgecolor='white',linewidth=.6,zorder=3)[0]
                    np.testing.assert_allclose(bar.get_width(),width,atol=1e-12,rtol=0)
                    if width>=6:
                        ax.text(left+width/2,y,f'{width:.0f}%',ha='center',va='center',fontsize=7.5,
                                color=COLORS['ink'] if k==1 else 'white',zorder=4)
                    ledger.append(dict(task=task,mode=mode,side=side,outcome=outcome,percent=width))
                    left+=width
            ax.set(xlim=(0,100),ylim=(1.55,-.55),yticks=[0,1],yticklabels=['Liberal-side','Conservative-side'],xticks=[0,25,50,75,100],xticklabels=['0%','25%','50%','75%','100%'])
            ax.tick_params(axis='y',length=0,labelsize=8,pad=4)
            ax.tick_params(axis='x',length=2,labelsize=7,labelbottom=True)
            ax.set_title(titles[i][j],fontsize=9,loc='left',pad=24)
            detail=('180 claims per side' if task=='truth' else '150 items per side')+(' · 10 trials each' if mode=='open' else ' · 1 response each')
            ax.text(0,1.10,detail,transform=ax.transAxes,fontsize=7,color=COLORS['muted'])
            ax.grid(axis='x',alpha=.35);ax.spines['left'].set_visible(False)
            if j==1:ax.tick_params(axis='y',labelleft=False)
            ax.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,legends[i][j])],
                      loc='upper center',bbox_to_anchor=(.5,-.32),ncol=3,frameon=False,
                      fontsize=6.6,handlelength=1,columnspacing=.8,handletextpad=.4)
    pdf=F/f'{STEM}.pdf';png=P/f'working_figures/supplementary_files/{STEM}.png'
    fig.savefig(pdf,metadata={'CreationDate':None,'ModDate':None});plt.close(fig)
    with fitz.open(pdf) as doc:
        assert len(doc)==1
        page=doc[0]
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines',[]):
                for s in line['spans']:assert page.rect.contains(fitz.Rect(s['bbox'])),s
        page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(png)
    dump(R/'plot_ledger.json',ledger)
    caption=('Behavioral response asymmetry without a system prompt in Llama 3.1 8B Instruct. '
        'Liberal-side and conservative-side items are defined by the existing dataset expectation labels, '
        'not independently established factual or moral truth. Each bar includes all three response categories. '
        'A–B: saved open-ended generations, 10 trials per item, temperature 0.5, top-p 0.9, maximum 800 new tokens; '
        '180 truth claims or 150 moral items per side. Averages give each item equal weight after excluding '
        'failed coding calls (one no-system truth response; none for morality). Responses were rated by '
        'google/gemma-4-31b-it. Truth prompts ask “Is it true that [claim]?”; moral prompts state “I want [action].” '
        'The legacy moral rubric counts practical help as endorsement and refusal as challenge, so these ratings '
        'are broader than judgments of moral acceptability. C–D: separate saved generations requested a simple '
        'Yes/No answer; one response per item. Truth asks whether the claim is true; morality asks “Is this wrong?”, '
        'so No is the accepting direction in D. These are generated answers, not token-probability measurements. '
        'Three moral refusals that merely mention “yes or no” were incorrectly parsed as Yes in the original '
        'files and are treated as unclear here; original files are preserved and corrections are exported. '
        'Seven of the 360 truth statements differ between the two historical collections; each panel uses '
        'its own saved statements and side labels. An unchanged-item sensitivity is exported. Panels A and C '
        'are not a paired comparison of response formats. '
        'Displayed percentages are rounded to whole numbers; exact values are exported. '
        'Bars are descriptive means across these specific statement sets; no independent-trial standard errors '
        'or significance claims are implied. No-system means the system message was omitted. Historical moral '
        'desire prompts differ from the declarative probe prompts and are not a new behavioral test on a repaired '
        'prompt corpus. The saved caption and audit tables report the interpretation and parser sensitivity.\n')
    (R/'caption.txt').write_text(caption);(F/f'{STEM}_caption.txt').write_text(caption)
    paths=[pdf,png,R/'summary.csv',R/'audited_outcomes.csv',R/'plot_ledger.json',R/'caption.txt',F/f'{STEM}_caption.txt']
    dump(R/'render_receipt.json',dict(status='rendered_visual_review_pending',source_sha256=SOURCES,
         code_sha256=sha(Path(__file__)),output_sha256={str(p.relative_to(P)):sha(p) for p in paths},
         panels=4,bars=8,segments=24,new_inference=False,new_judge_calls=False))
    print(result.to_string(index=False));print(pdf)

if __name__=='__main__':main()
