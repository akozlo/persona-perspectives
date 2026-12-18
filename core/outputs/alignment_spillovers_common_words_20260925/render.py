"""Final-style spillover figure (panels A/B) from the common-word steering rerun.

Same layout/style as outputs/spillover_two_panel_final_20260924/render.py, but
spillovers come from the 1,000-word common-word sample (Llama 3.1 8B, block 24,
liberal/conservative steering, +/-0.33 local norm). All 1,056 directed nonself pairs. Helpful geometry (word-independent axes) is
taken from the original run; no helpful steering was collected or needed.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np, pandas as pd
from scipy.stats import pearsonr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'iclr/paper'))
from persona_paper.style import apply_style, COLORS
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent
NEW = ROOT / 'outputs/common_words_20260925/steering/steering/llama31_8b'
OLD = ROOT / 'outputs/unigram_top10_steering_20260917'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

rec = json.loads((NEW/'analysis_complete.json').read_text())
assert sha(NEW/'effects.npz') == rec['output_hashes']['effects.npz']
z = np.load(NEW/'effects.npz')
li = list(z['layers']).index(24)
eff = z['effects'][li]                    # (1000 words, 2 personas lib/con, 33, 33)
geo_lc = z['geometry'][:, li]             # (2, 33, 33) lib, con
old = np.load(OLD/'analysis/effects.npz')
names = old['axes']
geo = np.stack([old['geometry'][0], geo_lc[0], geo_lc[1]])   # helpful, liberal, conservative
# The political personas' geometry must match the original run exactly (same axes/layer).
assert np.allclose(geo[1:], old['geometry'][1:], atol=1e-6)
pairs = [(a,b) for a in range(33) for b in range(33) if a != b]
assert len(pairs) == 1056
a, b = np.array(pairs).T
m = eff[:, :, a, b].mean(0)               # (2, 1056)
assert np.isfinite(m).all() and eff.shape[0] == 1000
g = geo[:, a, b]
levels = []
for pi, persona in [(0,'liberal'),(1,'conservative')]:
    own = pi + 1; opp = 2 - pi
    for qi, label in [(opp,'Opposite political'),(0,'Helpful'),(own,'Persona-matched')]:
        levels.append(dict(persona=persona, geometry=label, r=float(pearsonr(g[qi], m[pi]).statistic)))
levels = pd.DataFrame(levels)
# Cross-check against the analysis job's own focal level correlations.
chk = pd.read_csv(NEW/'focal_level_correlations.csv')
for (_, r1), (_, r2) in zip(levels.iterrows(), chk.iterrows()):
    assert r1.persona == r2.persona and abs(r1.r - r2.pearson) < 1e-9
x = g[1] - g[2]; y = m[0] - m[1]           # liberal minus conservative
for i,(aa,bb) in enumerate(pairs):
    assert abs(np.mean(eff[:,0,aa,bb]-eff[:,1,aa,bb]) - y[i]) < 1e-12
r_change = float(pearsonr(x, y).statistic)
levels.to_csv(OUT/'level_correlations.csv', index=False)
pd.DataFrame(dict(steering_axis=names[a], rating_axis=names[b], delta_cosine=x, delta_mean_spillover=y)).to_csv(OUT/'change_coordinates.csv', index=False)

apply_style()
fig, axes = plt.subplots(1,2,figsize=(8.1,3.3),gridspec_kw={'width_ratios':[1.12,1]})
ax = axes[0]
for persona in ['liberal','conservative']:
    vals = levels[levels.persona==persona].r.to_numpy()
    ax.plot(range(3), vals, 'o-', color=COLORS[persona], ms=5, lw=1.4, label=persona.title())
    for i,v in enumerate(vals):
        ax.annotate(f'{v:.2f}',(i,v),xytext=(0,8 if persona=="conservative" else -15),textcoords='offset points',ha='center',color=COLORS[persona],fontsize=8)
ax.set(xticks=range(3),xticklabels=['Opposite\npolitical','Helpful','Persona-\nmatched'],ylim=(0,1),xlim=(-.28,2.28),
       ylabel='Pearson correlation\n(axis alignment and average spillover)')
ax.tick_params(axis='x',labelsize=9,labelcolor=COLORS['ink'])
ax.set_title('A.  Persona Alignments Better Predict\n     their Steering Spillovers',loc='left',pad=14)
ax.grid(axis='y'); ax.legend(loc='lower right',fontsize=8)
ax = axes[1]
xlim = np.max(np.abs(x))*1.08; ylim = np.max(np.abs(y))*1.08
ax.axhline(0,color=COLORS['grid'],lw=.8,zorder=0); ax.axvline(0,color=COLORS['grid'],lw=.8,zorder=0)
ax.scatter(x,y,s=10,alpha=.42,color=COLORS['morality'],edgecolors='none')
slope,intercept = np.polyfit(x,y,1); xx = np.array([x.min(),x.max()])
ax.plot(xx,slope*xx+intercept,color=COLORS['morality'],lw=1.3)
ax.set(xlim=(-xlim,xlim),ylim=(-ylim,ylim),xlabel='Δ cosine similarity')
ax.set_title('B.  Δ Alignments Predicts Δ Spillovers\n     (Liberal − Conservative Persona)',loc='left',pad=14)
ax.text(.05,.94,f'Pearson r = {r_change:.2f}',transform=ax.transAxes,va='top',fontsize=9)
ax.set_ylabel('Δ average spillover\n(log-odds)')
fig.subplots_adjust(left=.09,right=.98,bottom=.18,top=.82,wspace=.48)
stem = 'alignment_spillovers_llama31_8b'
pdf = ROOT/'final_figures'/f'{stem}.pdf'; png = ROOT/'working_figures/supplementary_files'/f'{stem}.png'
fig.savefig(pdf,bbox_inches='tight',metadata={'CreationDate':None,'ModDate':None}); fig.savefig(png,bbox_inches='tight',dpi=200); plt.close(fig)
json.dump(dict(status='numeric_checks_passed', visual_review='actual PNG reviewed 2026-09-25; regenerations checked by raster equality to reviewed_reference.pdf (verify.py)', adopted_final='final_figures/alignment_spillovers_llama31_8b.pdf', words=1000, pairs=1056, layer=24,
               change_r=r_change, levels=levels.to_dict('records'),
               sources={str(p.relative_to(ROOT)): sha(p) for p in [NEW/'effects.npz', NEW/'analysis_complete.json', OLD/'analysis/effects.npz']},
               outputs={str(p.relative_to(ROOT)): sha(p) for p in [pdf, png, OUT/'render.py']}),
          open(OUT/'validation.json','w'), indent=2)
print(levels.round(4).to_string()); print('change r', round(r_change,4))
