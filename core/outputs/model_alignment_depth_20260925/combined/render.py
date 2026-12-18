"""Presentation-only two-panel depth figure using the final manuscript style."""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys

import fitz
import numpy as np

R = Path(__file__).resolve().parent
SOURCE = R.parent
P = R.parents[2]
sys.path.insert(0, str(P / 'iclr/paper'))
from persona_paper.style import apply_style, COLORS
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb, to_hex
from matplotlib.lines import Line2D

STEM = 'model_alignment_by_depth_combined_20260925'
PDF = P / 'final_figures' / f'{STEM}.pdf'
PNG = P / 'working_figures/supplementary_files' / f'{STEM}.png'
MEAN_ALPHA = .25
MEAN_WIDTH = 5.5


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    PDF.parent.mkdir(parents=True, exist_ok=True)
    receipt = json.loads((SOURCE / 'completion_review.json').read_text())
    sources = {}
    for name in ['plot_data.npz', 'cbow_by_depth.csv', 'llm_pairs_by_depth.csv', 'llm_mean_by_depth.csv']:
        p = SOURCE / name
        h = sha(p)
        assert h == receipt['artifacts'][str(p.relative_to(P))]
        sources[str(p.relative_to(P))] = h
    z = np.load(SOURCE / 'plot_data.npz')
    depths, pairs, cbow, means = [z[k] for k in ['depth_percent', 'llm_pairs', 'cbow', 'arithmetic_mean']]
    assert pairs.shape == (7, 28) and cbow.shape == (7, 8)
    np.testing.assert_array_equal(pairs.mean(axis=1), means)
    cbow_means = cbow.mean(axis=1)
    np.testing.assert_allclose(cbow_means, [math.fsum(row)/8 for row in cbow], atol=1e-15, rtol=0)
    mean_csv = R / 'cbow_mean_by_depth.csv'
    with mean_csv.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['matched_depth_percent', 'arithmetic_mean_pearson_r', 'model_count'])
        writer.writerows((d, m, 8) for d, m in zip(depths, cbow_means))
    font = apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(11.2 * .85, 5.0 * .85 * .90))
    fig.subplots_adjust(left=.078, right=.986, bottom=.235, top=.75, wspace=.25)
    for ax in axes:
        ax.set(xlim=(10, 90), ylim=(-.45, 1), xlabel='Layer depth (%)')
        ax.set_xticks(depths, [f'{d:g}' for d in depths])
        ax.set_yticks(np.arange(-.4, 1.01, .2))
        ax.set_xlabel('Layer depth (%)', fontsize=10, labelpad=4)
        ax.tick_params(labelsize=9)
        ax.grid(axis='y')
        ax.axhline(0, color='#BCC2C8', linewidth=.75, zorder=1)
    axes[0].set_ylabel('LLM–LLM correlation (r)', fontsize=10, labelpad=7)
    axes[1].set_ylabel('Correlation with word2vec (r)', fontsize=10, labelpad=7)
    axes[0].set_title('A.  Correlating changes in cosine similarities\n'
                      '     (Liberal Persona − Conserv. Persona)\n'
                      '     between LLMs', loc='left', fontsize=11, pad=13)
    axes[1].set_title('B.  Correlating changes in cosine similarities\n'
                      '     (Liberal Persona − Conserv. Persona)\n'
                      '     of LLMs with political word2vec embeddings',
                      loc='left', fontsize=11, pad=13)
    checked_lines = []
    for i in range(28):
        line, = axes[0].plot(depths, pairs[:, i], color=COLORS['liberal'], alpha=.17, lw=1.05, zorder=2)
        checked_lines.append((line, pairs[:, i]))
    line, = axes[0].plot(depths, means, color=COLORS['ink'], alpha=MEAN_ALPHA, lw=MEAN_WIDTH,
                        marker='o', markersize=3.5, zorder=4)
    checked_lines.append((line, means))
    legends = [axes[0].legend(handles=[
        Line2D([0], [0], color=COLORS['liberal'], alpha=.25, lw=1.05, label='Single LLM pair'),
        Line2D([0], [0], color=COLORS['ink'], alpha=MEAN_ALPHA, lw=MEAN_WIDTH, label='Mean across LLM pairs')],
        loc='upper center', bbox_to_anchor=(.5, -.22), ncol=2, fontsize=9,
        handlelength=2.6, columnspacing=1.8, borderaxespad=0)]
    labels = ['Llama 3.1 8B', 'Llama 3.1 70B', 'Ministral 3 8B', 'Ministral 3 14B',
              'Qwen 3 8B', 'Qwen 3 32B', 'Gemma 3 4B', 'Gemma 3 27B']
    bases = [COLORS[k] for k in ['liberal', 'conservative', 'morality', 'honesty']]
    colors = [c for base in bases for c in [base, to_hex(.67*np.array(to_rgb(base))+.33)]]
    handles = []
    for i, label in enumerate(labels):
        line, = axes[1].plot(depths, cbow[:, i], color=colors[i], lw=1.65, alpha=.88,
                            marker='o', ms=3.1, linestyle='-' if i % 2 == 0 else '--',
                            label=label, zorder=3)
        handles.append(line)
        checked_lines.append((line, cbow[:, i]))
    mean_line, = axes[1].plot(depths, cbow_means, color=COLORS['ink'], alpha=MEAN_ALPHA, lw=MEAN_WIDTH,
                             marker='o', ms=4, label='Mean of LLMs', zorder=5)
    checked_lines.append((mean_line, cbow_means))
    # Matplotlib fills columns first: one family per column, smaller above larger.
    order = list(range(8))
    model_legend = axes[1].legend(handles=[handles[i] for i in order], loc='upper right',
                    bbox_to_anchor=(1, -.22), ncol=4, fontsize=8.5, handlelength=1.6,
                    handletextpad=.5, columnspacing=1.0, borderaxespad=0)
    axes[1].add_artist(model_legend)
    legends.append(model_legend)
    # Place the mean in its own row above the rightmost (Gemma) column,
    # using the space beside the x-axis label rather than below the model keys.
    fig.canvas.draw()
    model_box = model_legend.get_window_extent(fig.canvas.get_renderer())
    anchor = fig.transFigure.inverted().transform((model_box.x1, model_box.y1))
    mean_legend = axes[1].legend(handles=[mean_line], loc='lower right',
                    bbox_to_anchor=anchor, bbox_transform=fig.transFigure,
                    fontsize=8.5, handlelength=1.6, handletextpad=.5, borderaxespad=0)
    legends.append(mean_legend)
    for line, values in checked_lines:
        np.testing.assert_array_equal(line.get_xdata(), depths)
        np.testing.assert_array_equal(line.get_ydata(), values)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    family_boxes = [t.get_window_extent(renderer) for t in model_legend.get_texts()]
    for i in range(0, 8, 2):
        assert abs(family_boxes[i].x0 - family_boxes[i+1].x0) < 1e-8
        assert family_boxes[i].y0 > family_boxes[i+1].y0
    assert len({round(b.x0, 6) for b in family_boxes}) == 4
    assert len({round(b.y0, 6) for b in family_boxes}) == 2
    mean_box = mean_legend.get_window_extent(renderer)
    model_box = model_legend.get_window_extent(renderer)
    assert abs(mean_box.x1 - model_box.x1) < 1e-8
    assert mean_box.y0 >= model_box.y1 - 1e-8
    assert not mean_box.overlaps(axes[1].xaxis.label.get_window_extent(renderer))
    for legend in legends:
        box = legend.get_window_extent(renderer)
        assert fig.bbox.contains(box.x0, box.y0) and fig.bbox.contains(box.x1, box.y1)
    fig.savefig(PDF, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    doc = fitz.open(PDF)
    assert len(doc) == 1
    page = doc[0]
    fonts = page.get_fonts()
    assert fonts and all('Jost' in f[3] for f in fonts), fonts
    text = page.get_text()
    assert 'Single LLM pair' in text and '28 unique LLM pairs' not in text
    assert text.count('Correlating changes in cosine similarities') == 2
    assert text.count('(Liberal Persona − Conserv. Persona)') == 2
    assert 'of LLMs with political word2vec embeddings' in text
    assert 'between LLMs' in text and 'Mean of LLMs' in text.splitlines() and 'Mean across LLMs' not in text
    assert '528 unique' not in text and 'Seven matched' not in text
    for block in page.get_text('dict')['blocks']:
        for line in block.get('lines', []):
            for span in line['spans']:
                x0, y0, x1, y1 = span['bbox']
                assert 0 <= x0 <= x1 <= page.rect.width and 0 <= y0 <= y1 <= page.rect.height
    page.get_pixmap(matrix=fitz.Matrix(2, 2)).save(PNG)
    style = P / 'iclr/paper/persona_paper/style.py'
    sources[str(style.relative_to(P))] = sha(style)
    for p in (style.parent / 'assets/fonts').glob('*.ttf'):
        sources[str(p.relative_to(P))] = sha(p)
    (R / 'caption.md').write_text('''Combined presentation of the existing depth trajectories. Left: all 28 unique unordered pairs among the eight paper LLMs, with an equal-weight arithmetic mean shown as a 5.5pt grey line at 25% opacity; CBOW and self-correlations excluded. Right: each LLM compared with the fixed canonical CBOW word2vec matrix, with a 5.5pt grey line at 25% opacity showing the equal-weight arithmetic mean of the eight correlations at each depth. Both show Pearson correlation of liberal-minus-conservative axis-cosine differences across 528 unique relationships among 33 axes. LLM contrasts use persona prompts; CBOW contrasts use separately trained liberal/conservative corpora and average within-seed matrices across three seeds. Historical 330-pair LLM definitions and adopted 1,153-pair CBOW definitions are unchanged. The seven x positions are matched proportional depth slots; actual saved blocks are rounded by model. Correlations compare contrast patterns, not overall semantic similarity or effect magnitude. No new inference, analysis-layer selection or independent-edge uncertainty claim.

Presentation: shared bundled Jost* Book/Medium and manuscript style, inter-LLM panel left, word2vec panel right, no footer, 'Single LLM pair' legend. Requested three-line titles read 'Correlating changes in cosine similarities' / '(Liberal Persona − Conserv. Persona)' / the panel-specific comparison, in 11pt type. Panel B model legend has four family columns and two size rows, smaller above larger, with a separate mean key directly above the Gemma column, aligned to the right edge. Figure dimensions are 9.52 by 3.825 inches: 15% narrower and a further 10% shorter than the preceding 11.2 by 4.25 inch presentation. All font sizes are unchanged. Original 259 plotted numerical values remain unchanged; seven arithmetic means added, exported in cbow_mean_by_depth.csv. Earlier standalone PDFs and the previous combined presentation are retained. Adopted into final_figures by the user; the renderer writes directly to the final PDF path.
''')
    result = dict(status='numeric_complete_visual_review_pending', font_family=font,
                  pdf_fonts=[f[3] for f in fonts], checked_data_lines=len(checked_lines),
                  checked_coordinates=7*len(checked_lines), source_sha256=sources,
                  pdf_text_bounds='passed', footer_removed=True,
                  panel_b_model_legend='four family columns, two size rows; coordinate checks passed',
                  mean_definition='Equal-weight arithmetic mean of eight LLM–CBOW Pearson correlations per depth',
                  output_sha256={str(p.relative_to(P)): sha(p) for p in [PDF, PNG, Path(__file__), R/'caption.md', mean_csv]})
    (R / 'validation.json').write_text(json.dumps(result, indent=2)+'\n')
    (R / 'index.html').write_text(f'<!doctype html><meta charset="utf-8"><title>Combined alignment by depth</title><style>body{{max-width:1400px;margin:30px auto;font:17px system-ui}}img{{width:100%}}</style><p><a href="../../../final_figures/{PDF.name}">PDF</a> · <a href="caption.md">Caption and methods</a></p><img src="../../../working_figures/supplementary_files/{PNG.name}" alt="Inter-LLM alignment left and alignment with word2vec embeddings right">')
    print(json.dumps(dict(pdf=str(PDF),font_family=font,pdf_fonts=result['pdf_fonts'],checked_coordinates=result['checked_coordinates']),indent=2))


if __name__ == '__main__':
    main()
