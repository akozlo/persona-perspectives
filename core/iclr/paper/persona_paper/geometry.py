"""Publication figures for axis cosines and unigram projection correlations.

All displays use fixed axis signs/order and the prespecified proportional depth.
Matrices and the plotted political-axis profiles are exported at full precision.
"""
from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np

from .geometry_data import (MODEL_LABELS, PERSONAS, REFERENCE_LAYERS, bank_location,
                            data_directory, export_data, load_data, sha256, write_json)
from .style import COLORS, DIVERGING, SEQUENTIAL, apply_style, save_figure

METRICS = (("axis_cosine", "Axis-vector cosine"),
           ("projection_r", "Unigram projection correlation"))
PERSONA_LABELS = {"baseline":"Empty system prompt", "helpful":"Helpful AI prompt",
                  "liberal":"Liberal persona", "conservative":"Conservative persona"}
DELTA_LIMIT = 2.0  # The full mathematical difference range; identical across models.


def inventory(root):
    directory = data_directory(root)
    result = {}
    for model_id, label in MODEL_LABELS.items():
        path = directory / f"{model_id}.npz"
        available = path.exists() and path.with_suffix(".json").exists()
        bank_dir, config = bank_location(Path(root),model_id)
        result[model_id] = dict(label=label, available=available,
            status="complete" if available else "compact_tables_not_prepared",
            banks_available=bank_dir.is_dir(),
            source_files=[str(path),str(path.with_suffix(".json"))] if available else [],
            personas=list(PERSONAS), pooling="lt", reference_layers=list(REFERENCE_LAYERS),
            word_coordinates_available=(directory/f"{model_id}_word_illustration.npz").exists(),
            models_excluded=["OLMo"])
    return result


def _label(name):
    return str(name).replace("-", "–")


def _difference(data, metric, index):
    personas = list(data["personas"])
    return data[metric][personas.index("liberal"),index] - data[metric][personas.index("conservative"),index]


def _heatmap(ax, matrix, names=None, limit=DELTA_LIMIT, triangular=True, indexed=False):
    values = np.ma.array(matrix, mask=np.triu(np.ones_like(matrix,dtype=bool)) if triangular else False)
    cmap = DIVERGING.copy()
    cmap.set_bad("white")
    image = ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, interpolation="none")
    n = len(matrix)
    if names is not None:
        labels = [_label(name) for name in names]
        ax.set_xticks(range(n),labels,rotation=62,ha="right",rotation_mode="anchor",fontsize=6.6)
        ax.set_yticks(range(n),labels,fontsize=6.6)
    elif indexed:
        positions = [0,8,16,24,32]
        ax.set_xticks(positions,[str(i+1) for i in positions],fontsize=7)
        ax.set_yticks(positions,[str(i+1) for i in positions],fontsize=7)
    else:
        ax.set_xticks([])
        ax.set_yticks([])
    ax.tick_params(length=0,pad=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if triangular:
        ax.plot([-.5,n-.5],[-.5,n-.5],color="#DBDDDE",lw=.6)
    return image


def _title(data, receipt, index):
    return f'{receipt["label"]} · block {int(data["layers"][index])}/{receipt["model_depth"]} · last-token pooling'


def _footnote(fig, text, y=.012):
    fig.text(.5,y,text,ha="center",va="bottom",fontsize=7.3,color=COLORS["muted"])


def _axis_key(fig, names, top=.20, bottom=.025):
    for i, name in enumerate(names):
        column, row = divmod(i,11)
        fig.text(.085+.31*column,top-row*(top-bottom)/10,
                 f"{i+1:2d}   {_label(name)}",fontsize=7.1,va="top")


def _reorganization(data, receipt, index):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(12.6,7.2))
    fig.subplots_adjust(left=.14,right=.93,bottom=.29,top=.87,wspace=.43)
    for letter,ax,(metric,label) in zip("AB",axes,METRICS):
        matrix = _difference(data,metric,index)
        image = _heatmap(ax,matrix,data["names"])
        ax.set_title(f"{letter}   {label}",loc="left",pad=12)
        values = matrix[np.tril_indices(33,-1)]
        without_political = matrix[1:,1:][np.tril_indices(32,-1)]
        ax.text(.62,.85,f"All 528 relationships\nMean |change|  {np.mean(np.abs(values)):.3f}\n\nWithout political axis\nMean |change|  {np.mean(np.abs(without_political)):.3f}",
                transform=ax.transAxes,ha="center",va="top",fontsize=8,color=COLORS["muted"],linespacing=1.4)
    cax = fig.add_axes([.955,.34,.012,.43])
    bar = fig.colorbar(image,cax=cax,ticks=[-2,-1,0,1,2])
    bar.set_label("Liberal − conservative",labelpad=8)
    fig.suptitle(_title(data,receipt,index),y=.955,fontsize=12)
    _footnote(fig,"Fixed canonical axis order and signs · 528 distinct relationships · 17,572 non-stop, non-anchor unigrams\n"
                  "Projection correlations combine persona-dependent changes in both words and axes. Differences are descriptive.")
    return fig


def _profiles(data,receipt,index):
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    fig,axes=plt.subplots(1,2,figsize=(10.2,9.1),sharey=True)
    fig.subplots_adjust(left=.22,right=.98,bottom=.105,top=.86,wspace=.10)
    rows=np.arange(32)
    names=data["names"][1:]
    for letter,ax,(metric,label) in zip("AB",axes,METRICS):
        values=data[metric][:,index,1:,0]
        ax.axvline(0,color="#B7BCC0",lw=.7,zorder=0)
        for row in rows:
            ax.axhspan(row-.5,row+.5,color="#F6F6F3" if row%2==0 else "white",zorder=0)
            ax.plot(values[[2,3],row],[row,row],color="#AEB4B8",lw=1.1,zorder=1)
        for persona,marker,offset in (("baseline","|",-.15),("helpful","|",.15),
                                      ("liberal","o",0),("conservative","o",0)):
            p=PERSONAS.index(persona)
            ax.scatter(values[p],rows+offset,s=21 if marker=="o" else 38,
                       marker=marker,color=COLORS[persona],linewidth=.85,zorder=3)
        ax.set_xlim(-1.04,1.04)
        ax.set_xticks([-1,-.5,0,.5,1])
        ax.set_yticks(rows,[_label(n) for n in names],fontsize=8)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.set_ylim(31.6,-.7)
        ax.set_xlabel("Relation to the liberal–conservative axis")
        ax.set_title(f"{letter}   {label}",loc="left",pad=12)
        ax.spines["left"].set_visible(False)
    handles=[Line2D([],[],color=COLORS[p],marker="|" if p in ("baseline","helpful") else "o",
                    linestyle="none",markersize=7,label=PERSONA_LABELS[p]) for p in PERSONAS]
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.55,.925),ncol=4,columnspacing=1.8)
    fig.suptitle(_title(data,receipt,index),y=.97,fontsize=12)
    _footnote(fig,"Every nonpolitical axis is shown; the positive pole is named first. Connecting lines join the two political personas.\n"
                  "Empty and helpful prompts are distinct reference conditions; helpful does not establish ideological neutrality.")
    return fig


def _conditions(data,receipt,index):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(11.5,8.0))
    fig.subplots_adjust(left=.09,right=.93,bottom=.30,top=.90,hspace=.12,wspace=.13)
    for row,(metric,label) in enumerate(METRICS):
        for col,persona in enumerate(PERSONAS):
            ax=axes[row,col]
            image=_heatmap(ax,data[metric][col,index],limit=1,indexed=True)
            if row==0:
                ax.set_title(PERSONA_LABELS[persona],fontsize=9)
            if col==0:
                ax.set_ylabel(label,fontsize=9,labelpad=12)
    cax=fig.add_axes([.955,.34,.013,.49])
    fig.colorbar(image,cax=cax,ticks=[-1,-.5,0,.5,1]).set_label("Within-persona relation")
    fig.suptitle(_title(data,receipt,index),y=.96,fontsize=12)
    _axis_key(fig,data["names"],top=.235,bottom=.025)
    return fig


def _word_data(directory):
    loaded={}
    reference_terms=None
    for model in MODEL_LABELS:
        path=Path(directory)/f"{model}_word_illustration.npz"
        if not path.exists():
            continue
        receipt=json.loads(path.with_suffix(".json").read_text())
        if receipt["status"]!="complete" or receipt["data_sha256"]!=sha256(path):
            raise ValueError("Unigram illustration hash mismatch")
        with np.load(path,allow_pickle=False) as archive:
            data={key:archive[key] for key in archive.files}
        if data["coordinates"].shape!=(4,17572,2) or data["personas"].tolist()!=list(PERSONAS) or data["axes"].tolist()!=["liberal-conservative","good-bad"]:
            raise ValueError("Unexpected unigram illustration identity")
        if not np.isfinite(data["coordinates"]).all():
            raise ValueError("Nonfinite unigram coordinates")
        if reference_terms is not None:
            np.testing.assert_array_equal(data["terms"],reference_terms)
        reference_terms=data["terms"]
        loaded[model]=(data,receipt)
    return loaded


def _word_scales(loaded):
    """One common extent, binning, and density scale across every available model."""
    import matplotlib.pyplot as plt
    values=np.concatenate([data["coordinates"].reshape(-1,2) for data,_ in loaded.values()])
    low=values.min(axis=0);high=values.max(axis=0);margin=.035*(high-low)
    extent=tuple(map(float,(low[0]-margin[0],high[0]+margin[0],low[1]-margin[1],high[1]+margin[1])))
    fig,ax=plt.subplots()
    maximum=1
    for data,_ in loaded.values():
        for xy in data["coordinates"]:
            bins=ax.hexbin(xy[:,0],xy[:,1],gridsize=38,extent=extent,mincnt=1)
            if int(bins.get_array().sum())!=17572:
                raise ValueError("Word-density display dropped observations")
            maximum=max(maximum,float(bins.get_array().max()))
            bins.remove()
    plt.close(fig)
    return extent,maximum


def _word_panel(ax,xy,correlation,scales,small=False):
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import MaxNLocator
    extent,maximum=scales
    bins=ax.hexbin(xy[:,0],xy[:,1],gridsize=38,extent=extent,mincnt=1,
                   cmap=SEQUENTIAL,norm=LogNorm(vmin=1,vmax=maximum),linewidths=0,rasterized=True)
    if int(bins.get_array().sum())!=17572:
        raise ValueError("Hexbin display dropped words")
    ax.axhline(0,color="#B8BDBE",lw=.4,zorder=0);ax.axvline(0,color="#B8BDBE",lw=.4,zorder=0)
    ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.set_box_aspect(1)
    ax.text(.04,.95,f"r = {correlation:.3f}",transform=ax.transAxes,ha="left",va="top",fontsize=6.1 if small else 8)
    ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3))
    if small:
        ax.tick_params(labelsize=5.8,length=2,pad=2)
    return bins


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
        if len(points.get_offsets()) != 17572:
            raise ValueError("Scatter display dropped words")
        ax.axhline(0,color="#B8BDBE",lw=.4,zorder=0)
        ax.axvline(0,color="#B8BDBE",lw=.4,zorder=0)
        ax.set_xlim(extent[:2]);ax.set_ylim(extent[2:]);ax.set_box_aspect(1)
        ax.xaxis.set_major_locator(MaxNLocator(3));ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.tick_params(axis="both",labelsize=9.5)
        ax.text(.96,.91,f"r = {data['correlations'][i]:.3f}",transform=ax.transAxes,
                ha="right",va="top",fontsize=9,fontweight="bold",color=colors[persona],alpha=.80)
        ax.set_title(PERSONA_LABELS[persona],fontsize=14,color=colors[persona],pad=9)
        ax.text(.03,.035,r"$\leftarrow$ conservative",transform=ax.transAxes,
                ha="left",va="bottom",fontsize=9,alpha=.65)
        ax.text(.97,.035,r"liberal $\rightarrow$",transform=ax.transAxes,
                ha="right",va="bottom",fontsize=9,alpha=.65)
        ax.text(.035,.84,r"good $\rightarrow$",transform=ax.transAxes,rotation=90,
                ha="left",va="top",fontsize=9,alpha=.65)
        ax.text(.035,.15,r"$\leftarrow$ bad",transform=ax.transAxes,rotation=90,
                ha="left",va="bottom",fontsize=9,alpha=.65)
    # Separate text artists keep opacity local to the semantic names. The bundled
    # italic face has no bold variant, so a light stroke supplies synthetic weight.
    italic = FontProperties(fname=str(Path(__file__).parent / "assets/fonts/Jost-400-BookItalic.ttf"),size=13)
    label_color = "#505660"
    def label_piece(text, semantic=False, rotation=0):
        props=dict(fontsize=13,rotation=rotation,color=label_color)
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


def _word_supplement(loaded,scales):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(4,len(loaded),figsize=(max(9,1.45*len(loaded)+1.5),7.85),sharex=True,sharey=True,squeeze=False)
    fig.subplots_adjust(left=.07,right=.94,bottom=.13,top=.87,wspace=.12,hspace=.15)
    for col,(model,(data,_)) in enumerate(loaded.items()):
        for row,persona in enumerate(PERSONAS):
            ax=axes[row,col]
            bins=_word_panel(ax,data["coordinates"][row],data["correlations"][row],scales,small=True)
            if row==0:
                ax.set_title(f"{MODEL_LABELS[model]}\nBlock {int(data['layer'])}",fontsize=7.3,pad=8)
            if col==0:
                ax.set_ylabel(PERSONA_LABELS[persona],fontsize=7.4,labelpad=7,color=COLORS[persona])
    cax=fig.add_axes([.965,.22,.010,.56])
    fig.colorbar(bins,cax=cax).set_label("Words per hexagon",fontsize=8)
    fig.suptitle("The same vocabulary under four personas",y=.975,fontsize=12)
    fig.text(.5,.925,"x: projection on liberal–conservative axis     ·     y: projection on good–bad axis",ha="center",fontsize=9)
    _footnote(fig,"All 17,572 unigrams in every panel · cosine coordinates · matched reference block 24/32 only\n"
                  "Shared plot limits, hexagonal bins and logarithmic count scale across models. Correlations use unbinned words.",y=.025)
    return fig


def _supplement_matrices(loaded,index,metric,label):
    import matplotlib.pyplot as plt
    columns=min(4,len(loaded))
    rows=math.ceil(len(loaded)/columns)
    fig,axes=plt.subplots(rows,columns,figsize=(3.02*columns,2.85*rows+2.45),squeeze=False)
    fig.subplots_adjust(left=.05,right=.91,bottom=2.05/(2.85*rows+2.45),top=.93,wspace=.19,hspace=.25)
    for ax,(model_id,(data,receipt)) in zip(axes.flat,loaded.items()):
        image=_heatmap(ax,_difference(data,metric,index),indexed=True)
        ax.set_title(f'{receipt["label"]}\nBlock {int(data["layers"][index])}/{receipt["model_depth"]}',fontsize=9)
    for ax in list(axes.flat)[len(loaded):]:
        ax.set_visible(False)
    cax=fig.add_axes([.94,.35,.013,.43])
    fig.colorbar(image,cax=cax,ticks=[-2,-1,0,1,2]).set_label("Liberal − conservative")
    fig.suptitle(f"{label} changes across models",y=.985,fontsize=12)
    _axis_key(fig,next(iter(loaded.values()))[0]["names"],top=1.75/(2.85*rows+2.45),bottom=.024)
    return fig


def _supplement_profiles(loaded,index):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(max(9.5,len(loaded)*1.0+4.0),8.4))
    # Avoid sharing axes: model labels remain legible on both panels.
    fig.subplots_adjust(left=.21,right=.94,bottom=.18,top=.90,wspace=.19)
    names=next(iter(loaded.values()))[0]["names"][1:]
    for letter,ax,(metric,label) in zip("AB",axes,METRICS):
        matrix=np.stack([_difference(data,metric,index)[1:,0] for data,_ in loaded.values()],axis=1)
        image=ax.imshow(matrix,cmap=DIVERGING,vmin=-DELTA_LIMIT,vmax=DELTA_LIMIT,aspect="auto",interpolation="none")
        ax.set_xticks(range(len(loaded)),[receipt["label"] for _,receipt in loaded.values()],rotation=42,ha="right",fontsize=8)
        ax.set_yticks(range(32),[_label(n) for n in names] if letter=="A" else [""]*32,fontsize=8)
        ax.set_title(f"{letter}   {label}",loc="left",pad=12)
        ax.tick_params(length=0,pad=4)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xticks(np.arange(-.5,len(loaded),1),minor=True)
        ax.set_yticks(np.arange(-.5,32,1),minor=True)
        ax.grid(which="minor",color="white",linewidth=.7)
        ax.tick_params(which="minor",length=0)
    cax=fig.add_axes([.963,.25,.012,.57])
    fig.colorbar(image,cax=cax,ticks=[-2,-1,0,1,2]).set_label("Liberal − conservative")
    fig.suptitle("Changes in relations to the liberal–conservative axis",y=.97,fontsize=12)
    _footnote(fig,f"All 32 nonpolitical axes · fixed canonical order and signs · matched reference block {REFERENCE_LAYERS[index]}/32\n"
                  "Identical scales across models and estimators. These are descriptive differences, not significance tests.")
    return fig


def _supplement_conditions(loaded,index,metric,label):
    """All four reference/political conditions in one model-aligned page."""
    import matplotlib.pyplot as plt
    width=max(8.8,1.38*len(loaded)+2.0)
    fig,axes=plt.subplots(4,len(loaded),figsize=(width,8.5),squeeze=False)
    fig.subplots_adjust(left=.075,right=.94,bottom=.23,top=.89,wspace=.13,hspace=.13)
    for col,(model_id,(data,receipt)) in enumerate(loaded.items()):
        for row,persona in enumerate(PERSONAS):
            ax=axes[row,col]
            image=_heatmap(ax,data[metric][row,index],limit=1)
            ax.set_xticks([0,16,32],["1","17","33"],fontsize=5.5)
            ax.set_yticks([0,16,32],["1","17","33"],fontsize=5.5)
            if row==0:
                ax.set_title(f'{receipt["label"]}\nBlock {int(data["layers"][index])}/{receipt["model_depth"]}',fontsize=7.4,pad=8)
            if col==0:
                ax.set_ylabel(PERSONA_LABELS[persona],fontsize=8,labelpad=7)
    cax=fig.add_axes([.963,.31,.011,.49])
    fig.colorbar(image,cax=cax,ticks=[-1,-.5,0,.5,1]).set_label("Within-persona relation")
    fig.suptitle(f"{label}: all four persona conditions",y=.97,fontsize=12)
    _axis_key(fig,next(iter(loaded.values()))[0]["names"],top=.183,bottom=.027)
    return fig


def _write_tables(output,model_id,data,index):
    path=output/"supplementary_files"/f"geometry_{model_id}_ref{REFERENCE_LAYERS[index]}_values.csv"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("w",newline="") as handle:
        writer=csv.writer(handle)
        writer.writerow(["model","reference_block","actual_block","metric","persona","axis_a","axis_b","value","n_terms"])
        for metric,_ in METRICS:
            cells=[(p,data[metric][pi,index]) for pi,p in enumerate(PERSONAS)]
            cells.append(("liberal_minus_conservative",_difference(data,metric,index)))
            for persona,matrix in cells:
                for i,j in zip(*np.tril_indices(33,-1)):
                    writer.writerow([model_id,REFERENCE_LAYERS[index],int(data["layers"][index]),metric,persona,
                                     data["names"][i],data["names"][j],float(matrix[i,j]),int(data["n_terms"]) if metric=="projection_r" else ""])
    return path


def build(root, output, model_ids, layout="individual", reference_layer=24):
    """Render only completed compact data; use geometry_data.prepare to rebuild."""
    if layout not in ("individual","panels","supplement","combined"):
        raise ValueError(f"Unknown geometry layout: {layout}")
    if reference_layer not in REFERENCE_LAYERS:
        raise ValueError(f"Reference block must be one of {REFERENCE_LAYERS}")
    if not model_ids or len(set(model_ids))!=len(model_ids):
        raise ValueError("Select distinct model IDs")
    unknown=set(model_ids)-set(MODEL_LABELS)
    if unknown:
        raise ValueError(f"Unknown or excluded models: {sorted(unknown)}")
    font=apply_style(root)
    output=Path(output)
    output.mkdir(parents=True,exist_ok=True)
    index=REFERENCE_LAYERS.index(reference_layer)
    directory=data_directory(root)
    loaded={model_id:load_data(directory,model_id) for model_id in model_ids}
    words=_word_data(directory) if reference_layer==24 else {}
    word_scales=_word_scales(words) if words else None
    paths=[]
    suffix="" if reference_layer==24 else f"_ref{reference_layer}"
    if layout=="individual":
        for model_id,(data,receipt) in loaded.items():
            for name,plot in (("geometry_changes",_reorganization),("geometry_profiles",_profiles),("geometry_conditions",_conditions)):
                paths+=save_figure(plot(data,receipt,index),output/f"{name}_{model_id}{suffix}")
            if model_id in words:
                paths+=save_figure(_word_illustration(model_id,words[model_id][0],word_scales),output/f"geometry_words_{model_id}")
    else:
        for metric,label in METRICS:
            paths+=save_figure(_supplement_matrices(loaded,index,metric,label),output/f"geometry_{metric}_supplement{suffix}")
            paths+=save_figure(_supplement_conditions(loaded,index,metric,label),output/f"geometry_{metric}_conditions_supplement{suffix}")
        paths+=save_figure(_supplement_profiles(loaded,index),output/f"geometry_profiles_supplement{suffix}")
        if words:
            selected_words={model:words[model] for model in model_ids if model in words}
            if selected_words:
                paths+=save_figure(_word_supplement(selected_words,word_scales),output/"geometry_words_supplement")
    for model_id,(data,_) in loaded.items():
        paths.append(_write_tables(output,model_id,data,index))
        if model_id in words:
            for extension in (".npz",".json"):
                target=output/"supplementary_files"/f"geometry_words_{model_id}_data{extension}"
                shutil.copy2(directory/f"{model_id}_word_illustration{extension}",target)
                paths.append(target)
    provenance=output/"supplementary_files"/f"geometry_{'individual' if layout=='individual' else 'supplement'}{suffix}_provenance.json"
    write_json(provenance,dict(status="complete",models=model_ids,layout=layout,reference_layer=reference_layer,
        font=font,difference="liberal minus conservative",difference_limits=[-DELTA_LIMIT,DELTA_LIMIT],
        source_data_sha256={m:receipt["data_sha256"] for m,(_,receipt) in loaded.items()},
        word_coordinates_sha256={m:words[m][1]["data_sha256"] for m in model_ids if m in words},
        word_display_scales={"extent":list(word_scales[0]),"count_max":word_scales[1],"models":list(words),"gridsize":38,"count_norm":"log"} if words and layout!="individual" else
            {"extent":list(word_scales[0]),"models":list(words),"rendering":"scatter",
             "points_per_panel":17572,"alpha":.05,"point_size":5,"direction_label_alpha":.65,
             "persona_colors":{p:({"baseline":"#888888","helpful":"#718B75"}.get(p,COLORS[p])) for p in PERSONAS}} if words else None,
        matrix_convention="33 fixed axes; strict lower triangle excludes self-cosines and duplicate pairs",
        selection="All axes and eligible unigrams; fixed canonical order; no ranking by observed effects",
        files={str(p.relative_to(output)):sha256(p) for p in paths} ))
    paths.append(provenance)
    return paths
