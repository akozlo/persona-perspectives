"""Two-by-two skinny vertical bars, using the reviewed layout-draft data."""
from pathlib import Path
import argparse, csv, hashlib, html, json, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch
from matplotlib.text import Text
import fitz

ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--numerals',choices=['horizontal'],default='horizontal')
args=parser.parse_args()
OUT.mkdir(parents=True,exist_ok=True)
PREV=ROOT/'outputs/axis_relationship_layouts_20260924'
SOURCE=PREV/'source_values.csv'
STEM='top4_axis_alignments_llama31_8b'
PDF=ROOT/'final_figures'/f'{STEM}.pdf'
PNG=ROOT/'working_figures/supplementary_files'/f'{STEM}.png'
sys.path.insert(0,str(ROOT/'iclr/paper'))
from persona_paper.style import apply_style, COLORS

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return list(csv.DictReader(p.open()))
def numeral(v):
    return f'{0.0 if abs(v)<.005 else v:.2f}'.replace('0.','.').replace('-','−')

complete=json.loads((PREV/'complete.json').read_text())
prior=json.loads((PREV/'validation.json').read_text())
assert complete['status']==prior['status']=='complete'
assert sha(PREV/'validation.json')==complete['validation_sha256']
assert sha(SOURCE)==complete['artifact_sha256'][str(SOURCE.relative_to(ROOT))]
for rel,h in prior['source_sha256'].items(): assert sha(ROOT/rel)==h
RANK_SOURCE=ROOT/'iclr/01_semantic_axes/runs/llama31_8b_lt/axis_cosines.csv'
paths=[SOURCE,PREV/'complete.json',PREV/'validation.json',ROOT/'iclr/paper/persona_paper/style.py',RANK_SOURCE]
source_hashes={str(p.relative_to(ROOT)):sha(p) for p in paths}
data=read(SOURCE)
focals=list(dict.fromkeys(r['focal_axis'] for r in data))
assert len(data)==20 and len(focals)==4
full={(r['persona'],tuple(sorted([r['axis_a'],r['axis_b']]))):float(r['cosine']) for r in read(RANK_SOURCE) if r['model']=='meta-llama/Llama-3.1-8B-Instruct' and r['pooling']=='lt' and r['layer']=='24' and r['persona'] in ['liberal','conservative']}
assert len(full)==1056
all_axes=sorted({a for _,pair in full for a in pair})
scores={a:np.mean([abs(v-full['conservative',pair]) for (p,pair),v in full.items() if p=='liberal' and a in pair]) for a in all_axes}
ranking=sorted(all_axes,key=lambda a:(-scores[a],a))
assert ranking[:4]==focals
panel_ranks={a:ranking.index(a)+1 for a in focals}
personas=['liberal','baseline','conservative']
labels={'liberal':'Liberal Persona','baseline':'No System Prompt','conservative':'Conservative Persona'}
font=apply_style()
plt.rcParams.update({'font.family':[font,'DejaVu Sans'],'xtick.color':'#444C57','ytick.color':'#444C57'})
width,height=7.92,4.65 * .80 * 1.05
row_padding=4.65 * .80 * .05
panel_height=1.15 * .80
fig=plt.figure(figsize=(width,height))
legend=fig.legend(handles=[Patch(facecolor=COLORS[p],label=labels[p]) for p in personas],loc='lower center',bbox_to_anchor=(.53,.005 * 3.72 / height),ncol=3,fontsize=10,handlelength=1.45,handletextpad=.5,columnspacing=1.5,borderaxespad=0)
axes=[];ledger=[];numeric_labels=[]
for i,focal in enumerate(focals):
    col,row=i%2,i//2
    left=(.57+4.28*col)*.9;bottom=(2.88-1.96*row) * .80 + (row_padding if row == 0 else 0)
    ax=fig.add_axes([left/width,bottom/height,3.375/width,panel_height/height]);axes.append(ax)
    subset=[r for r in data if r['focal_axis']==focal]
    assert [int(r['comparison_rank']) for r in subset]==list(range(1,6))
    x=np.arange(5)
    for offset,p in zip([-1,0,1],personas):
        values=[float(r[p+'_cosine']) for r in subset]
        bars=ax.bar(x+offset*.15,values,width=.14,color=COLORS[p],zorder=3)
        for r,v,b in zip(subset,values,bars):
            assert b.get_height()==v and -.65<v<.65
            np.testing.assert_allclose(b.get_facecolor(),to_rgba(COLORS[p]),atol=0,rtol=0)
            ledger.append(dict(focal_axis=focal,partner_axis=r['comparison_axis'],persona=p,cosine=v,bar_height=b.get_height(),bar_width=b.get_width(),bar_x_center=b.get_x()+b.get_width()/2,color=COLORS[p]))
            direction=1 if v>=0 else -1
            artist=ax.annotate(numeral(v),(b.get_x()+b.get_width()/2,v),xytext=(0,direction*1.5),textcoords='offset points',ha='center',va='bottom' if direction>0 else 'top',fontsize=6.5,weight='normal',rotation=90 if args.numerals=='vertical' else 0,color=COLORS[p],annotation_clip=False,zorder=5)
            numeric_labels.append(dict(artist=artist,axes=ax,direction=direction,offset=1.5,x_offset=0,anchor_y=v,repositioned=False,focal_axis=focal,partner_axis=r['comparison_axis'],persona=p,value=v,label=numeral(v)))
    ax.set_title(f"{panel_ranks[focal]}. {focal.replace('-', '–')}",loc='left',fontsize=11,pad=9,weight='medium')
    ax.set_ylim(-.65,.65);ax.set_yticks([-.5,0,.5],['−.5','0','.5'],fontsize=9.5)
    ax.set_xlim(-.48,4.48)
    ax.set_xticks(x,[r['comparison_axis'].replace('-','–\n',1) for r in subset],fontsize=8.5)
    ax.tick_params(axis='x',length=0,pad=9);ax.tick_params(axis='y',length=2,pad=3)
    ax.axhline(0,color='#59616A',lw=.8,zorder=4)
    ax.grid(axis='y',color='#E4E7EA',lw=.6)
    ax.spines['bottom'].set_visible(False)
fig.text(.012,.53,'Cosine similarity',rotation=90,fontsize=10,va='center')
fig.canvas.draw();renderer=fig.canvas.get_renderer()
# Keep labels anchored at their bar's x position; separate near-equal values vertically.
for i,entry in enumerate(numeric_labels):
    artist=entry['artist']
    for attempt in range(25):
        box=artist.get_window_extent(renderer).expanded(1.08,1.12)
        collides=any(other['axes'] is entry['axes'] and box.overlaps(other['artist'].get_window_extent(renderer)) for other in numeric_labels[:i])
        if not collides: break
        entry['offset']+=1
        artist.set_position((0,entry['direction']*entry['offset']))
    else: raise AssertionError('Unable to separate value labels')
fig.canvas.draw();renderer=fig.canvas.get_renderer()
# Some labels clear other text but extend over a neighboring colored bar.
# Move those labels into white space, keeping color and near-original x alignment.
def clear_of_bars(entry,box):
    return not any(box.overlaps(b.get_window_extent(renderer)) for b in entry['axes'].patches)

for entry in numeric_labels:
    artist=entry['artist']
    box=artist.get_window_extent(renderer).expanded(1.04,1.08)
    if clear_of_bars(entry,box): continue
    x=artist.xy[0]
    anchor_y=0.0 if entry['value']<0 else entry['value']
    artist.xy=(x,anchor_y);artist.set_va('bottom')
    candidates=[]
    for dx in [0,2.5,-2.5,5,-5]:
        for dy in np.arange(1.5,36,1):
            artist.set_position((dx,float(dy)))
            bb=artist.get_window_extent(renderer).expanded(1.04,1.08)
            if not clear_of_bars(entry,bb): continue
            if any(other is not entry and bb.overlaps(other['artist'].get_window_extent(renderer)) for other in numeric_labels): continue
            if any(bb.overlaps(ax._left_title.get_window_extent(renderer)) or any(bb.overlaps(t.get_window_extent(renderer)) for t in ax.get_xticklabels()) for ax in axes): continue
            if bb.y1>entry['axes'].bbox.y1+1 or bb.y0<entry['axes'].bbox.y0: continue
            candidates.append((float(dy)+2*abs(dx),dx,float(dy)))
    assert candidates,('No clear label position',entry['focal_axis'],entry['partner_axis'],entry['persona'])
    _,dx,dy=min(candidates)
    artist.set_position((dx,dy))
    entry.update(anchor_y=anchor_y,x_offset=dx,direction=1,offset=dy,repositioned=True)
fig.canvas.draw();renderer=fig.canvas.get_renderer()
for t in fig.findobj(match=Text):
    if not t.get_visible() or not t.get_text(): continue
    bb=t.get_window_extent(renderer);box=fig.bbox
    assert bb.x0>=box.x0-1 and bb.x1<=box.x1+1 and bb.y0>=box.y0-1 and bb.y1<=box.y1+1,(t.get_text(),bb)
for ax in axes:
    ticks=ax.get_xticklabels()
    for a,b in zip(ticks,ticks[1:]):
        assert not a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer)),(a.get_text(),b.get_text())
for ax in axes:
    for other in axes:
        for tick in other.get_xticklabels():
            assert not ax._left_title.get_window_extent(renderer).overlaps(tick.get_window_extent(renderer))
    for tick in ax.get_xticklabels():
        assert not legend.get_window_extent(renderer).overlaps(tick.get_window_extent(renderer))
for i,entry in enumerate(numeric_labels):
    bb=entry['artist'].get_window_extent(renderer)
    assert clear_of_bars(entry,bb.expanded(1.04,1.08)),('Label intersects a bar',entry['label'])
    for other in numeric_labels[:i]: assert not bb.overlaps(other['artist'].get_window_extent(renderer))
    for ax in axes:
        for tick in ax.get_xticklabels(): assert not bb.overlaps(tick.get_window_extent(renderer)),(entry['label'],tick.get_text())
fig.savefig(PDF,metadata={'Creator':'Persona Perspectives','CreationDate':None,'ModDate':None})
fig.savefig(PNG,dpi=200);plt.close(fig)
with fitz.open(PDF) as doc:
    assert len(doc)==1
    doc[0].get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False).save(OUT/'pdf_preview.png')
assert len(ledger)==60
with (OUT/'plot_coordinates.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(ledger[0]));w.writeheader();w.writerows(ledger)
number_rows=[dict(focal_axis=e['focal_axis'],partner_axis=e['partner_axis'],persona=e['persona'],value=e['value'],displayed_value=e['label'],font_points=6.5,rotation_degrees=0,offset_points=e['direction']*e['offset'],x_offset_points=e['x_offset'],label_anchor_y=e['anchor_y'],repositioned=e['repositioned'],color=COLORS[e['persona']]) for e in numeric_labels]
with (OUT/'numeric_labels.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(number_rows[0]));w.writeheader();w.writerows(number_rows)
(OUT/'source_values.csv').write_bytes(SOURCE.read_bytes())
caption='''Two-by-two version of the reviewed B layout, with skinny vertical grouped bars. Conditions remain Liberal, No system prompt, Conservative, in that left-to-right order within every group. All 60 original within-persona cosine values, four focal axes, and five ranked partners per panel are unchanged. Each panel uses a common −.65 to +.65 scale. Partner labels wrap at the pole separator into two horizontal lines. All bars carry 6.5pt color-matched two-decimal values with no leading zero; values that round to zero display .00. Near-equal labels are displaced slightly outward to avoid overlap while retaining their bar's horizontal position. Bar width is approximately .10 inch. The figure is 3.906 inches high, 5% taller than the preceding 3.72-inch layout. The added .186 inch is placed entirely between the two plot rows; panel heights and font sizes remain unchanged. Paper colors and bundled Jost font retained. Llama 3.1 8B Instruct, block 24, historical lt pooling, original 33-axis/330-anchor-pair geometry. Focal axes and partners were selected by absolute liberal–conservative relational changes; each plotted cosine is a level, not a change. Both axes in a relationship are conditioned on the displayed persona. No system prompt is not Helpful AI. These are descriptive selected relationships without uncertainty intervals.'''
(OUT/'caption.md').write_text(caption+'\n')
caption += ' Crowded horizontal values are moved into white space clear of every bar; negative values may be labeled above the zero baseline. Their signs and colors are unchanged, and text positions do not encode values.'
caption += ' Panel numbers are ranks in mean absolute liberal–conservative cosine change across all 32 other axes (not only the five displayed partners). Panel headings use 11 pt type and 9 pt padding; the overall plot title is omitted. Legend labels are Liberal Persona, No System Prompt, Conservative Persona. The figure is 7.92 inches wide (10% narrower than 8.8 inches), with 8.5 pt partner labels.'
(OUT/'caption.md').write_text(caption+'\n')
(OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Vertical bar grid</title><style>body{font:16px system-ui;color:#303741;max-width:1050px;margin:30px auto;padding:0 20px}p{line-height:1.5}img{width:845px;max-width:100%;border:1px solid #e7e9eb}a{color:#527ea5}</style><h1>Two-by-two vertical bars</h1><p><a href="'+html.escape(os.path.relpath(PDF,OUT))+'">PDF</a> · <a href="source_values.csv">Values</a></p><img src="pdf_preview.png"><p>'+html.escape(caption)+'</p>')
assert all(sha(ROOT/p)==h for p,h in source_hashes.items())
validation=dict(status='numeric_complete_visual_review_pending',source_sha256=source_hashes,source_values_byte_identical=True,plotted_values_and_colors_checked=60,text_within_canvas=True,category_labels_nonoverlapping=True,panel_headings_nonoverlapping=True,numeric_labels_nonoverlapping=True,numeric_labels_clear_of_categories=True,width_inches=width,height_inches=height,panel_height_inches=panel_height,legend_position='bottom',height_ratio_to_previous=1.05,added_row_padding_inches=row_padding,bar_width_inches=.14*3.375/4.96,category_font_points=8.5,tick_font_points=9.5,shared_limits=[-.65,.65],direct_value_labels=True,numeric_font_points=6.5,numeric_orientation=args.numerals,numeric_labels=60,maximum_label_offset_points=max(e['offset'] for e in numeric_labels),palette={p:COLORS[p] for p in personas},files_sha256={str(p.relative_to(ROOT)):sha(p) for p in [PDF,PNG,OUT/'pdf_preview.png',OUT/'plot_coordinates.csv',OUT/'numeric_labels.csv',OUT/'source_values.csv',OUT/'caption.md',OUT/'index.html',Path(__file__)]})
(OUT/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
validation.update(numeric_labels_clear_of_all_bars=True,repositioned_labels=sum(e['repositioned'] for e in numeric_labels),maximum_horizontal_label_shift_points=max(abs(e['x_offset']) for e in numeric_labels))
validation.update(panel_ranking=[dict(rank=panel_ranks[a],axis=a,mean_absolute_cosine_change=float(scores[a]),partners=32) for a in focals],panel_heading_font_points=11,panel_heading_pad_points=9,overall_title=False,legend_labels=[labels[p] for p in personas])
(OUT/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(PDF)
print(json.dumps({k:v for k,v in validation.items() if not k.endswith('sha256')},indent=2))
