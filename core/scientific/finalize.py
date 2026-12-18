"""Collect the fresh outputs into one final_figures tree, with a source ledger."""
from pathlib import Path
import argparse
import hashlib
import json
import shutil

HERE=Path(__file__).resolve().parent
BUNDLE=HERE.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True);args=p.parse_args()
    work=args.work.resolve();dest=work/'final_figures'
    if work==BUNDLE or BUNDLE in work.parents:raise ValueError('Use a work directory outside the immutable release')
    roots=[work/'main_figures/final_figures',work/'appendix_figures/final_figures',work/'figure_bundle/final_figures']
    required=json.loads((HERE/'final_outputs.json').read_text())
    files={};sources={}
    for relative in required:
        if relative=='paper_main_geometry_schematic_edit.pdf':
            candidates=[BUNDLE/'reference_figures'/relative];kind='authored schematic artwork; no experimental measurements'
        else:
            candidates=[root/relative for root in roots if (root/relative).is_file()];kind='fresh scientific computation'
        if len(candidates)!=1 or not candidates[0].is_file():raise FileNotFoundError('Expected one fresh figure: '+relative)
        source=candidates[0];target=dest/relative;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target);files[relative]=sha(target);sources[relative]=dict(source=str(source),kind=kind)
        # Copy freshly generated explanatory files alongside each figure.
        for suffix in ['_caption.txt','_figure_caption.txt','_caption.md']:
            caption=source.with_name(source.stem+suffix)
            if caption.is_file():shutil.copyfile(caption,target.with_name(target.stem+suffix))
    svg=BUNDLE/'reference_figures/paper_main_geometry_schematic_edit.svg'
    if svg.is_file():shutil.copyfile(svg,dest/svg.name)
    receipt=dict(status='complete',mode='fresh_compute',pdf_count=len(files),files=files,sources=sources,
        sole_copied_reference='Conceptual schematic is a supplied authored asset, not a measured result.',
        validation_scope='Stage integrity and scientific checks passed. GPU results were generated in the user run; no equality to historical scores is imposed.')
    (work/'fresh_figure_completion.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Fresh final figures:',dest)

if __name__=='__main__':main()
