"""Publish the six-page appendix and adjacent caption/method text in final_appendix."""
from pathlib import Path
import json,html,hashlib,shutil,re
import fitz
R=Path(__file__).resolve().parent;P=R.parents[1]
FINAL=P/'final_figures/final_appendix'
BEST=P/'outputs/probe_shared_depth_per_model_20260925'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
entries=[
    ('word_geometry_all_models_20260925','Word geometry',1,'Eight models; four personas; common-word geometry.'),
    ('alignment_spillovers_all_models_original_words_20260925','Alignment and steering spillovers',1,'Four family plots and eight model scatterplots; original shared steering sample, including generated additions.'),
    ('top4_axis_alignments_all_models_20260925','Top-four axis relationships',2,'Four models per page; horizontal bars and shared cosine ticks.'),
    ('probe_shared_depth_per_model_20260925','Probe validation and controversial distributions',2,'One page each for truth and morality. Each model has ONE shared depth across both probes and both tasks. Pairwise significance is recomputed; captions and methods are saved separately.')]

compiled=FINAL/'appendix_figures_compiled_20260925.pdf'
merged=fitz.open();toc=[];sources=[]
for stem,title,pages,note in entries:
    path=FINAL/(stem+'.pdf')
    with fitz.open(path) as source:
        assert len(source)==pages
        start=len(merged)+1;toc.append([1,title,start]);merged.insert_pdf(source)
        sources.append(dict(path=str(path.relative_to(P)),sha256=sha(path),start_page=start,pages=pages))
merged.set_toc(toc);merged.set_metadata({'title':'Compact eight-model appendix','subject':'Six figure pages; captions and pairwise significance methods saved separately'})
merged.save(compiled,garbage=4,deflate=True,no_new_id=True);merged.close()
shutil.copy2(compiled,R/compiled.name)
checked=0
with fitz.open(compiled) as joined:
    assert len(joined)==6
    for source in sources:
        with fitz.open(P/source['path']) as original:
            for i,page in enumerate(original):
                reproduced=joined[source['start_page']-1+i]
                assert page.rect==reproduced.rect
                assert page.get_pixmap().samples==reproduced.get_pixmap().samples
                checked+=1
    assert all('Partisan changes in probe-assigned probability' not in page.get_text() for page in joined)

text_files={
    'appendix_captions_20260925.md':R/'captions.md',
    'probe_shared_depth_per_model_20260925_caption.txt':BEST/'caption.txt',
    'probe_significance_methods_20260925.txt':R/'probe_significance_methods.txt',
    'README.md':R/'package_readme.md',
    'probe_shared_depth_per_model_20260925_selected_depths.csv':BEST/'selected_models.csv'}
for name,source in text_files.items():shutil.copy2(source,FINAL/name)
import pandas as pd
paired=pd.read_csv(BEST/'significance/results.csv',float_precision='round_trip')
paired=paired[paired.display=='adopted_appendix'];assert len(paired)==64
paired=paired[['model','task','family','side','hidden','statements','topics','expected_mean_gap_pp','mean_ci_low_pp','mean_ci_high_pp','mean_p_two_sided','mean_p_holm_all_versions','mean_significant','mean_conclusion','liberal_median_percent','conservative_median_percent','expected_median_gap_pp','median_gap_at_least_5pp']]
pairpath=FINAL/'probe_shared_depth_per_model_20260925_pairwise_significance.csv'
paired.to_csv(pairpath,index=False)
plain=re.sub(r'^#+\s*','',(R/'captions.md').read_text(),flags=re.MULTILINE).replace('**','').replace('`','')
(FINAL/'appendix_captions_20260925.txt').write_text(plain)

receipt=R/'completion_review.json';status='Generated from bundled saved results'
if receipt.exists():
    review=json.loads(receipt.read_text());expected=review.get('output_sha256',{})
    matches=bool(expected) and all((P/name).exists() and sha(P/name)==digest for name,digest in expected.items())
    status=review['status'] if matches else 'Outputs changed; actual-PDF visual review pending'
base='../../final_figures/final_appendix/'
body=['<!doctype html><meta charset="utf-8"><title>Compact eight-model appendix</title>',
    '<style>body{max-width:1200px;margin:32px auto;font:17px system-ui;color:#303741;line-height:1.5}img{max-width:100%;border:1px solid #ddd}section{margin:35px 0}a{color:#376687}</style>',
    '<h1>Compact eight-model appendix</h1><p>'+html.escape(status)+'</p>',
    f'<p><strong><a href="{base}{compiled.name}">Open the full six-page appendix figure compilation</a></strong></p>',
    f'<p><a href="{base}appendix_captions_20260925.txt">All figure captions (text)</a> · <a href="{base}probe_shared_depth_per_model_20260925_caption.txt">Probe figure caption</a> · <a href="{base}probe_significance_methods_20260925.txt">Pairwise significance calculation</a> · <a href="{base}probe_shared_depth_per_model_20260925_selected_depths.csv">One depth per model</a> · <a href="{base}probe_shared_depth_per_model_20260925_pairwise_significance.csv">Pairwise results</a> · <a href="{base}README.md">File inventory</a></p>']
for stem,title,pages,note in entries:
    body.append(f'<section><h2>{html.escape(title)} · {pages} page'+('s' if pages>1 else '')+f'</h2><p>{html.escape(note)}</p><p><a href="{base}{stem}.pdf">Open PDF</a></p>')
    for page in range(1,pages+1):body.append(f'<img loading="lazy" src="../../working_figures/supplementary_files/{stem}_page{page}.png" alt="{html.escape(title)} page {page}">')
    body.append('</section>')
for path in [R/'index.html',FINAL/'index.html']:path.write_text('\n'.join(body)+'\n')
artifacts=[compiled,R/compiled.name,pairpath]+[FINAL/n for n in text_files]+[FINAL/'appendix_captions_20260925.txt']
(R/'compilation_receipt.json').write_text(json.dumps(dict(status='source_pages_reproduced_exactly',pages=checked,sources=sources,
    output=str(compiled.relative_to(P)),sha256=sha(compiled),output_sha256={str(f.relative_to(P)):sha(f) for f in artifacts},
    code_sha256=sha(Path(__file__))),indent=2)+'\n')
print(FINAL/'index.html')
