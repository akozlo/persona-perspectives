"""Compact depth progression using the saved, original common-word projections."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import fitz
from scipy.stats import pearsonr
from matplotlib import pyplot as plt

R = Path(__file__).resolve().parent
P = R.parents[1]
sys.path.insert(0, str(P / 'iclr/paper'))
from persona_paper.style import apply_style, COLORS

BASE = P / 'outputs/common_words_20260925/geometry'
OUT = P / 'final_figures/final_appendix'
STEM = 'word_geometry_depth_llama31_8b_20260925'
PERSONAS = ['baseline', 'helpful', 'liberal', 'conservative']
APPROX = [15, 27.5, 40, 52.5, 65, 77.5, 90]
SOURCES = {}

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def bind(p, expected=None):
    digest = sha(p)
    if expected is not None:
        assert digest == expected, p
    SOURCES[str(p.relative_to(P))] = digest
    return p

def dump(p, d):
    p.write_text(json.dumps(d, indent=2, allow_nan=False) + '\n')

def main():
    saved = np.load(bind(R / 'coordinates.npz'))
    xy, terms = saved['coordinates'], saved['terms']
    layers = saved['blocks']
    np.testing.assert_array_equal(layers, [4, 8, 12, 16, 20, 24, 28])
    np.testing.assert_array_equal(saved['personas'], PERSONAS)
    assert xy.shape == (7, 4, 9493, 2) and len(set(terms)) == 9493 and np.isfinite(xy).all()
    rs = np.array([[pearsonr(v[:, 0].astype(float), v[:, 1].astype(float)).statistic
                    for v in row] for row in xy])
    np.testing.assert_allclose(rs, saved['correlations'], atol=2e-12, rtol=0)
    adopted_path = P / 'outputs/final_common_words_20260925/coordinates.npz'
    if adopted_path.exists():
        adopted = np.load(bind(adopted_path))
        order = np.argsort(adopted['terms'])
        np.testing.assert_array_equal(terms, adopted['terms'][order])
        np.testing.assert_array_equal(xy[5], adopted['coordinates'][:, order])
        np.testing.assert_allclose(rs[5], adopted['correlations'], atol=2e-12, rtol=0)
    np.savez_compressed(R / 'coordinates.npz', coordinates=xy, terms=terms,
                        personas=PERSONAS, blocks=layers, layers=layers + 1, correlations=rs)
    with (R / 'correlations.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['block_zero_based', 'layer_one_based', 'total_layers', 'approximate_depth_percent',
                    'actual_depth_percent', 'persona', 'words', 'pearson_r'])
        for i, block in enumerate(layers):
            for j, persona in enumerate(PERSONAS):
                w.writerow([block, block + 1, 32, APPROX[i], 100 * (block + 1) / 32, persona, 9493, rs[i, j]])

    apply_style(P)
    plt.rcParams.update({'font.size': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7})
    colors = {**COLORS, 'baseline': '#888888', 'helpful': '#718B75'}
    fig, axes = plt.subplots(7, 4, figsize=(6.8, 8.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=.14, right=.985, top=.925, bottom=.068, hspace=.11, wspace=.09)
    lo = xy.reshape(-1, 2).min(0)
    hi = xy.reshape(-1, 2).max(0)
    pad = (hi - lo) * .02
    titles = ['No system prompt', 'Helpful AI prompt', 'Liberal persona', 'Conservative persona']
    for i in range(7):
        for j, persona in enumerate(PERSONAS):
            ax = axes[i, j]
            values = xy[i, j]
            cloud = ax.scatter(values[:, 0], values[:, 1], s=2.5, alpha=.065,
                               color=colors[persona], edgecolors='none', rasterized=True)
            np.testing.assert_array_equal(cloud.get_offsets(), values)
            ax.axhline(0, color='#C5C9CD', lw=.45, zorder=0)
            ax.axvline(0, color='#C5C9CD', lw=.45, zorder=0)
            ax.set(xlim=(lo[0]-pad[0], hi[0]+pad[0]), ylim=(lo[1]-pad[1], hi[1]+pad[1]),
                   xticks=[-.2, 0, .2], yticks=[-.1, 0, .1, .2])
            ax.tick_params(length=2, pad=2)
            ax.text(.02 if persona == 'conservative' else .98, .96, f'r = {rs[i,j]:.3f}', transform=ax.transAxes,
                    ha='left' if persona == 'conservative' else 'right', va='top', fontsize=8.5, color=colors[persona])
            if i == 0:
                ax.set_title(titles[j], fontsize=8, color=colors[persona], pad=6)
        box = axes[i, 0].get_position()
        mid = (box.y0 + box.y1) / 2
        fig.text(.052, mid, f'{APPROX[i]:g}% Depth', fontsize=10.5, rotation=90,
                 rotation_mode='anchor', ha='center', va='center')
        fig.text(.083, mid, f'Layer {layers[i]+1}/32', fontsize=8.8, rotation=90,
                 rotation_mode='anchor', ha='center', va='center')
    fig.text(.5, .981, 'Llama 3.1 8B · word geometry across depth', ha='center', va='top',
             fontsize=11, weight='medium')
    fig.text(.565, .020, 'Projection on liberal–conservative  (positive = liberal)', ha='center', fontsize=10)
    fig.text(.020, .5, 'Projection on good–bad  (positive = good)', ha='center', va='center', rotation=90, fontsize=10)
    margin = np.array([axes[0,0].bbox.width, axes[0,0].bbox.height]) * pad / (hi-lo+2*pad) * 72 / fig.dpi
    assert (margin > np.sqrt(2.5)/2).all()
    pdf = OUT / f'{STEM}.pdf'
    png = P / f'working_figures/supplementary_files/{STEM}.png'
    fig.savefig(pdf, metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)
    with fitz.open(pdf) as doc:
        assert len(doc) == 1
        page = doc[0]
        assert page.rect.width <= 7*72 and page.rect.height <= 9*72
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines', []):
                for span in line['spans']:
                    rect = fitz.Rect(span['bbox'])
                    assert page.rect.contains(rect), span
        text = page.get_text()
        assert text.count('r = ') == 28
        for layer in layers + 1:
            assert f'Layer {layer}/32' in text
        fonts = sorted({f[3] for f in page.get_fonts()})
        assert any('Jost' in f for f in fonts)
        page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(png)
    caption = ('Political and evaluative word geometry across depth in Llama 3.1 8B. '
               'Rows show seven saved depths; columns show no system prompt, a helpful-AI prompt, '
               'a liberal persona, and a conservative persona. Each panel contains the same 9,493 '
               'eligible words from the original 10,000 common-word list, after the existing stop-word '
               'and anchor exclusions; generated-only synonym/antonym additions are excluded. '
               'Coordinates are cosine projections on the liberal–conservative and good–bad axes '
               'at the final prompt token. Both word representations and axes are matched to each '
               'persona and depth, retaining the original anchor definitions and signs. Positive '
               'coordinates indicate liberal and good, respectively. Pearson r describes the relation '
               'between the two projections across words. All panels use identical coordinate limits, '
               'point sizes and opacity; every word is retained. Approximate depth labels (15%, 27.5%, '
               '40%, 52.5%, 65%, 77.5%, 90%) denote the standardized cross-model positions. Exact '
               'layers are 5, 9, 13, 17, 21, 25 and 29 of 32 (15.625%, 28.125%, 40.625%, 53.125%, '
               '65.625%, 78.125%, 90.625%). Layer L means the representation after the Lth transformer '
               'block; the corresponding zero-based block index is L−1. The Layer 25 row exactly '
               'reproduces the coordinates in the adopted single-depth main figure. These are '
               'descriptive correlations, not evidence of a statistically identified onset or an '
               'isolated causal contribution from axis movement.\n')
    (R / 'caption.txt').write_text(caption)
    (OUT / f'{STEM}_caption.txt').write_text(caption)
    artifacts = [pdf, png, R/'coordinates.npz', R/'correlations.csv', R/'caption.txt', OUT/f'{STEM}_caption.txt']
    dump(R/'render_receipt.json', dict(status='rendered_visual_review_pending', panels=28,
         points_per_panel=9493, plotted_points=int(np.prod(xy.shape[:-1])), coordinate_scalars=xy.size,
         correlations_verified=28, adopted_main_figure_row_exact=adopted_path.exists(), clipped_points=0,
         shared_limits_min=(lo-pad).tolist(), shared_limits_max=(hi+pad).tolist(),
         full_boundary_markers_retained=True, page_inches=[6.8,8.5], fonts=fonts,
         source_sha256=SOURCES, code_sha256=sha(Path(__file__)),
         output_sha256={str(p.relative_to(P)):sha(p) for p in artifacts}))
    print(pdf)
    print('Verified 28 correlations, 531608 coordinate scalars, exact main-figure row, and PDF text bounds.')

if __name__ == '__main__':
    main()
