"""Original adopted layout, with a data-driven point-count check."""
from pathlib import Path
import numpy as np
PERSONAS = ('baseline', 'helpful', 'liberal', 'conservative')
PERSONA_LABELS = {'baseline': 'Empty system prompt', 'helpful': 'Helpful AI prompt', 'liberal': 'Liberal persona', 'conservative': 'Conservative persona'}
from persona_paper.style import COLORS
ROOT = Path(__file__).resolve().parents[2]

def _word_illustration(model,data,scales):
    """Every unigram as a translucent point on the shared semantic-axis limits."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, VPacker, TextArea
    from matplotlib import patheffects
    from matplotlib.font_manager import FontProperties
    colors = {**COLORS, "baseline": "#888888", "helpful": "#718B75"}
    fig,axes=plt.subplots(1,4,figsize=(12.0,4.65),sharex=True,sharey=True)
    fig.subplots_adjust(left=.095,right=.985,bottom=.30,top=.79,wspace=.19)
    extent,_=scales
    for i,(ax,persona) in enumerate(zip(axes,PERSONAS)):
        xy=data["coordinates"][i]
        points=ax.scatter(xy[:,0],xy[:,1],s=5,alpha=.05,color=colors[persona],
                          edgecolors="none",rasterized=True)
        if len(points.get_offsets()) != len(data["terms"]):
            raise ValueError("Scatter display dropped words")
        ax.axhline(0,color="#B8BDBE",lw=.4,zorder=0)
        ax.axvline(0,color="#B8BDBE",lw=.4,zorder=0)
        ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.set_box_aspect(1)
        ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis="both",labelsize=11)
        ax.text(.96,.91,f"r = {data['correlations'][i]:.3f}",transform=ax.transAxes,
                ha="right",va="top",fontsize=10.5,fontweight="bold",color=colors[persona],alpha=.80)
        ax.set_title(PERSONA_LABELS[persona],fontsize=15,color=colors[persona],pad=9)
        ax.text(.03,.035,r"$\leftarrow$ conservative",transform=ax.transAxes,
                ha="left",va="bottom",fontsize=10.5,alpha=.65)
        ax.text(.97,.035,r"liberal $\rightarrow$",transform=ax.transAxes,
                ha="right",va="bottom",fontsize=10.5,alpha=.65)
        ax.text(.035,.84,r"good $\rightarrow$",transform=ax.transAxes,rotation=90,
                ha="left",va="top",fontsize=10.5,alpha=.65)
        ax.text(.035,.15,r"$\leftarrow$ bad",transform=ax.transAxes,rotation=90,
                ha="left",va="bottom",fontsize=10.5,alpha=.65)
    # Separate text artists keep opacity local to the semantic names. The bundled
    # italic face has no bold variant, so a light stroke supplies synthetic weight.
    italic = FontProperties(fname=str(ROOT / "iclr/paper/persona_paper/assets/fonts/Jost-400-BookItalic.ttf"),size=14)
    label_color = "#505660"
    def label_piece(text, semantic=False, rotation=0):
        props=dict(fontsize=14,rotation=rotation,color=label_color)
        if semantic:
            props.update(fontproperties=italic,alpha=.90,
                         path_effects=[patheffects.withStroke(linewidth=.35,foreground=label_color)])
        return TextArea(text,textprops=props)
    x_label=HPacker(children=[label_piece("Projection on "),label_piece("liberal–conservative",True)],
                    align="baseline",pad=0,sep=0)
    fig.add_artist(AnchoredOffsetbox(loc="lower center",child=x_label,frameon=False,
                   bbox_to_anchor=(.5,.16),bbox_transform=fig.transFigure,borderpad=0,pad=0))
    y_label=VPacker(children=[label_piece("good–bad",True,90),label_piece("Projection on ",rotation=90)],
                    align="center",pad=0,sep=0)
    axes[0].add_artist(AnchoredOffsetbox(loc="center",child=y_label,frameon=False,
                      bbox_to_anchor=(-.28,.5),bbox_transform=axes[0].transAxes,borderpad=0,pad=0))
    return fig
