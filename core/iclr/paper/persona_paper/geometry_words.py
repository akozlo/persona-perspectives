"""Rebuild compact focal unigram coordinates from existing full feature banks.

CPU only; no model inference, word selection, training or frozen-result edits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from .geometry_data import (MODEL_LABELS, PERSONAS, INPUT_HASHES, bank_location,
    construct_axes, cosine_matrix, eligible_terms, export_word_illustration,
    from_analysis, load_data, sha256, write_json)

AXES=("liberal-conservative","good-bad")


def prepare(root, destination, model_ids=None):
    root,destination=Path(root).resolve(),Path(destination).resolve()
    outputs=[]
    for model in model_ids or MODEL_LABELS:
        if model not in MODEL_LABELS:
            raise ValueError(f"Unknown or excluded model: {model}")
        if model=="llama31_8b":
            outputs.append(export_word_illustration(root/"iclr/01_semantic_axes/runs/llama31_8b_lt_unigrams",destination))
            continue
        data,receipt=load_data(destination,model)
        banks,config_path=bank_location(root,model)
        config=json.loads(config_path.read_text())
        input_dir=root/"iclr/01_semantic_axes/inputs"
        for name,digest in INPUT_HASHES.items():
            if sha256(input_dir/name)!=digest:
                raise ValueError(f"Frozen definition changed: {name}")
        definitions=json.loads((input_dir/"axes.json").read_text())["axes"]
        terms=json.loads((input_dir/"terms.json").read_text())
        objects=eligible_terms(terms,definitions)
        anchors=sorted({t for a in definitions for pair in a["pairs"] for t in pair})
        names=[a["name"] for a in definitions]
        columns=[names.index(a) for a in AXES]
        layer=int(data["layers"][5])
        coordinates=[];sources=[];correlations=[];scalar_errors=[];correlation_errors=[]
        order=np.argsort([row["term"] for row in objects])
        ordered_terms=np.asarray([objects[i]["term"] for i in order])
        if len(objects)!=17572:
            raise ValueError("Unigram universe changed")
        for pi,persona in enumerate(PERSONAS):
            suffix="" if persona=="baseline" else f"_sys-{persona}"
            path=banks/f"features{suffix}_lt.h5"
            meta_path=banks/f"metadata{suffix}_lt.json"
            meta=json.loads(meta_path.read_text())
            if meta["terms"]!=terms or meta["model"]!=config["model"] or meta["system_prompt"]!=config["personas"][persona]:
                raise ValueError("Bank identity differs from the full-vocabulary configuration")
            before=path.stat();digest=sha256(path)
            if digest!=meta["bank_sha256"]:
                raise ValueError("Source bank hash mismatch")
            li=meta["layer_indices"].index(layer)
            print(f"{model} / {persona}: projecting all {len(objects):,} unigrams at block {layer}",flush=True)
            with h5py.File(path,"r") as bank:
                np.testing.assert_array_equal(bank["__layer_indices__"][:],meta["layer_indices"])
                def vector(term):
                    value=bank[term.replace("/","_")][:]
                    if value.shape!=(7,meta["hidden_dim"]) or not np.isfinite(value).all():
                        raise ValueError(f"Invalid feature: {term}")
                    return value
                vectors={t:vector(t) for t in anchors}
                _,axes=construct_axes(vectors,definitions)
                np.testing.assert_array_equal(cosine_matrix(axes)[li],data["axis_cosine"][pi,5])
                all_units=axes/np.linalg.norm(axes,axis=-1,keepdims=True)
                units=all_units[li]
                scores=np.empty((len(objects),2),dtype=np.float32)
                for start in range(0,len(objects),256):
                    entries=objects[start:start+256]
                    # Match the original [words, seven layers, hidden] strides.
                    values=np.stack([vector(entry["term"]) for entry in entries])
                    x=values[:,li,:]
                    norms=np.linalg.norm(x,axis=1,keepdims=True)
                    if np.any(norms<=0):
                        raise ValueError("Zero-norm feature")
                    # Retain original 33-column float32 multiplication and batch size.
                    full=(x @ units.T)/norms
                    scores[start:start+len(entries)]=full[:,columns]
                    if start==0:
                        for wi in (0,len(entries)//2,len(entries)-1):
                            for column in columns:
                                a=axes[li,column].astype(float);v=x[wi].astype(float)
                                exact=float(a@v/(np.linalg.norm(a)*np.linalg.norm(v)))
                                scalar_errors.append(abs(exact-float(full[wi,column])))
                scores=scores[order]
                r=float(np.corrcoef(scores.astype(float),rowvar=False)[0,1])
                expected=data["projection_r"][pi,5,columns[0],columns[1]]
                correlation_errors.append(abs(r-expected))
                if abs(r-expected)>2e-7:
                    raise ValueError(f"Coordinate correlation changed: {r} != {expected}")
                coordinates.append(scores);correlations.append(r)
            after=path.stat()
            if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
                raise ValueError("Source bank changed during read")
            sources.append(dict(persona=persona,source=str(path.relative_to(root)),sha256=digest,metadata_sha256=sha256(meta_path),source_unchanged=True))
        if max(scalar_errors)>2e-6:
            raise ValueError("Independent scalar projection check failed")
        path=destination/f"{model}_word_illustration.npz"
        np.savez_compressed(path,coordinates=np.stack(coordinates),terms=ordered_terms,personas=np.asarray(PERSONAS),axes=np.asarray(AXES),layer=layer,correlations=np.asarray(correlations))
        write_json(path.with_suffix(".json"),dict(status="complete",model=model,data_sha256=sha256(path),
            sources=sources,matrix_data_sha256=receipt["data_sha256"],reference_layer=24,layer=layer,axes=list(AXES),n_words=17572,
            personas=list(PERSONAS),correlations=correlations,analysis_code_sha256=sha256(__file__),
            validation=dict(scalar_checks=len(scalar_errors),scalar_max_abs_error=max(scalar_errors),
                            all_four_projection_correlations_match=True,correlation_tolerance=2e-7,
                            correlation_max_abs_error=max(correlation_errors),fullbank_axes_identical=True),
            precision="Coordinates use the original float32 estimator; differences from saved float64 correlation accumulation up to 2e-7 are checked and reported, not described as bitwise equality.",
            selection="All eligible unigrams; political and good-bad axes fixed; no word selection or subsampling"))
        outputs.append(path)
    return outputs


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path)
    parser.add_argument("--analysis",type=Path,help="Completed portable axes analysis; select one --models ID")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--models",nargs="+",choices=list(MODEL_LABELS))
    args=parser.parse_args(argv)
    if args.analysis:
        if not args.models or len(args.models)!=1:
            parser.error("--analysis requires exactly one --models ID")
        from_analysis(args.analysis,args.output,args.models[0])
        export_word_illustration(args.analysis,args.output,args.models[0])
    elif args.root:
        prepare(args.root,args.output,args.models)
    else:
        parser.error("Provide --root or --analysis")


if __name__=="__main__":
    main()
