"""Render the adopted common-word figure directly to its final path."""
from pathlib import Path
import json,sys,hashlib,csv
import numpy as np
import fitz
R=Path(__file__).resolve().parent;ROOT=R.parents[1]
sys.path.insert(0,str(ROOT/'iclr/paper'))
from persona_paper.style import apply_style
from matplotlib import pyplot as plt
from layout import _word_illustration
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def main():
 source=ROOT/'iclr/paper/data/geometry/llama31_8b_word_illustration.npz'
 meta=source.with_suffix('.json');receipt=json.loads(meta.read_text());assert receipt['status']=='complete' and sha(source)==receipt['data_sha256']
 words_path=ROOT/'outputs/common_words_20260925/common_words.json';design=words_path.with_name('design.json');spec=json.loads(design.read_text());assert sha(words_path)==spec['common_words_sha256']
 common=json.loads(words_path.read_text());assert len(common)==len(set(common))==10000
 data=dict(np.load(source,allow_pickle=False));assert data['coordinates'].shape==(4,17572,2)
 keep=np.isin(data['terms'],common);assert int(keep.sum())==9493
 data['coordinates']=data['coordinates'][:,keep];data['terms']=data['terms'][keep]
 data['correlations']=np.array([np.corrcoef(x.astype(float),rowvar=False)[0,1] for x in data['coordinates']])
 revised=ROOT/'outputs/common_words_20260925/geometry/llama31_8b.npz';new=np.load(revised);names=new['names'].tolist();expected=new['projection_r'][:,5,names.index('liberal-conservative'),names.index('good-bad')]
 np.testing.assert_allclose(data['correlations'],expected,atol=2e-12,rtol=0)
 old_receipt=R/'before/outputs/final_figure_names_20260924/word_geometry_validation.json';prior=json.loads(old_receipt.read_text());extent=prior['shared_extent']
 apply_style(ROOT);fig=_word_illustration('llama31_8b',data,(extent,1))
 for ax,xy in zip(fig.axes,data['coordinates']):
  np.testing.assert_array_equal(ax.collections[0].get_offsets(),xy)
  assert len(ax.collections[0].get_offsets())==9493
 pdf=ROOT/'final_figures/word_geometry_llama31_8b.pdf';png=ROOT/'working_figures/supplementary_files/word_geometry_llama31_8b.png'
 fig.savefig(pdf,bbox_inches='tight',pad_inches=.08,metadata={'Creator':'Persona Perspectives','CreationDate':None,'ModDate':None});plt.close(fig)
 doc=fitz.open(pdf);assert len(doc)==1;page=doc[0];page.get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(png)
 for block in page.get_text('dict')['blocks']:
  for line in block.get('lines',[]):
   for span in line['spans']:
    box=fitz.Rect(span['bbox']);assert box.x0>=-.5 and box.y0>=-.5 and box.x1<=page.rect.width+.5 and box.y1<=page.rect.height+.5,span
 fonts=sorted({f[3] for f in page.get_fonts()})
 assert fonts==prior['fonts'],fonts
 assert list(page.rect)==prior['page_rectangle']
 np.savez_compressed(R/'coordinates.npz',**data)
 with (R/'correlations.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['persona','words','pearson_r']);w.writerows(zip(data['personas'],[9493]*4,data['correlations']))
 inputs=[source,meta,words_path,design,revised,old_receipt]
 code=[Path(__file__),R/'layout.py',ROOT/'iclr/paper/persona_paper/style.py']
 dump(R/'render_receipt.json',dict(status='rendered_visual_review_pending',population=10000,points_per_panel=9493,panels=4,removed_generated_only_objects=17572-9493,correlations=data['correlations'].tolist(),personas=data['personas'].tolist(),shared_extent=extent,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},code_sha256={str(p.relative_to(ROOT)):sha(p) for p in code},output_sha256={str(p.relative_to(ROOT)):sha(p) for p in [pdf,png,R/'coordinates.npz',R/'correlations.csv']},fonts=fonts,point_coordinates_verified=4*9493,note='Exact subset of prior coordinates; original anchors, block24, four-persona layout, alpha, colors, fonts and display limits retained. Existing stop/anchor exclusions applied to common-word list. Preview rasterized from actual final PDF.'))
 print(pdf);print('Correlations',data['correlations'].tolist())
if __name__=='__main__':main()
