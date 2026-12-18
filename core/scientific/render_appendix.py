"""Build appendix inputs from a new complete scientific run and render them.

All measurements, including all 140 test-family comparisons, come from WORK.
No archived measurements are copied into the fresh appendix.
"""
from pathlib import Path
import argparse,hashlib,json,os,shutil,subprocess,sys
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'iclr/paper'))
from persona_paper.geometry_data import MODEL_LABELS,PERSONAS
APP='outputs/appendix_all_models_20260925'
BEST='outputs/probe_shared_depth_per_model_20260925'
MAIN='outputs/probe_validation_controversial_grid_20260924'
DEPTH='outputs/word_geometry_depth_llama31_8b_20260925'
MODELS=list(MODEL_LABELS)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def csv(path):return pd.read_csv(path,float_precision='round_trip')
def corr(x,y):return float(pearsonr(np.asarray(x,float),np.asarray(y,float)).statistic)
def copy(source,dest):
    dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
def run(dest,script,*args):
    subprocess.run([sys.executable,str(dest/script),*args],cwd=dest,check=True,
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg'))
def templates(dest):
    assert dest.resolve()!=ROOT.resolve(),'Fresh outputs must be separate from the release inputs.'
    for folder in ['final_figures/final_appendix','working_figures/supplementary_files',APP,BEST,DEPTH]:
        (dest/folder).mkdir(parents=True,exist_ok=True)
    shutil.copytree(ROOT/'iclr/paper/persona_paper',dest/'iclr/paper/persona_paper',dirs_exist_ok=True,
        ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for folder,names in [(APP,['render.py','publish.py','captions.md','probe_significance_methods.txt','package_readme.md']),
                        (BEST,['render.py','verify.py','caption.txt','significance/design.json']),
                        (DEPTH,['render.py'])]:
        for name in names:copy(ROOT/folder/name,dest/folder/name)
    probe_renderer=dest/BEST/'render.py'
    probe_renderer.write_text(probe_renderer.read_text().replace("sig_receipt['status']=='saved_result_replay_inputs'", "sig_receipt['status']=='fresh_results_verified'"))
    copy(ROOT/'scripts/verify_appendix_compact.py',dest/'scripts/verify_appendix_compact.py')
    copy(ROOT/'scientific/templates/significance_analyze.py',dest/BEST/'significance/analyze.py')
    copy(ROOT/'scientific/templates/significance_verify.py',dest/BEST/'significance/verify.py')
def geometry(work,dest):
    coordinates={};rows=[];bars=[];rankings=[];depth_xy=[];depth_terms=None
    for model in MODELS:
        z=np.load(work/f'geometry/{model}.npz');names=z['names'].tolist();layer=int(z['layers'][5])
        assert z['axis_cosine'].shape==(4,7,33,33) and list(z['personas'])==list(PERSONAS)
        axes=[names.index('liberal-conservative'),names.index('good-bad')]
        xy=[];terms=None
        for persona in PERSONAS:
            scores=np.load(work/f'geometry/{model}_{persona}_scores.npz')
            np.testing.assert_array_equal(scores['names'],z['names']);np.testing.assert_array_equal(scores['layers'],z['layers'])
            order=np.argsort(scores['terms']);current=scores['terms'][order]
            assert len(current)==9493 and len(set(current))==9493
            if terms is None:terms=current
            np.testing.assert_array_equal(current,terms)
            values=scores['scores'][:,order][:,:,axes]
            assert values.shape==(7,9493,2) and np.isfinite(values).all()
            xy.append(values[5])
            if model=='llama31_8b':depth_xy.append(values);depth_terms=terms
        xy=np.array(xy);rs=[corr(v[:,0],v[:,1]) for v in xy]
        np.testing.assert_allclose(rs,z['projection_r'][:,5,axes[0],axes[1]],rtol=0,atol=2e-12)
        coordinates[model]=xy;coordinates[model+'_terms']=terms;coordinates[model+'_layer']=layer
        rows.extend(dict(model=model,persona=p,layer=layer,words=9493,r=r) for p,r in zip(PERSONAS,rs))
        g=z['axis_cosine'][:,5];delta=abs(g[2]-g[3]);score=delta.sum(1)/32
        order=sorted(range(33),key=lambda i:(-score[i],names[i]))
        for rank,i in enumerate(order,1):rankings.append(dict(model=model,rank=rank,axis=names[i],mean_absolute_change=score[i]))
        for rank,i in enumerate(order[:4],1):
            partners=sorted([j for j in range(33) if j!=i],key=lambda j:(-delta[i,j],tuple(sorted([names[i],names[j]]))))[:5]
            for other,j in enumerate(partners,1):
                for persona,pi in [('liberal',2),('baseline',0),('conservative',3)]:
                    bars.append(dict(model=model,layer=layer,focal_rank=rank,focal_axis=names[i],partner_rank=other,partner_axis=names[j],persona=persona,cosine=g[pi,i,j]))
    np.savez_compressed(dest/APP/'word_coordinates.npz',**coordinates)
    for name,data in [('word_correlations',rows),('axis_relationships',bars),('axis_rankings',rankings)]:pd.DataFrame(data).to_csv(dest/APP/(name+'.csv'),index=False)
    xy=np.stack(depth_xy,axis=1);layers=np.array([4,8,12,16,20,24,28])
    rs=np.array([[corr(v[:,0],v[:,1]) for v in row] for row in xy])
    np.savez_compressed(dest/DEPTH/'coordinates.npz',coordinates=xy,terms=depth_terms,personas=PERSONAS,blocks=layers,layers=layers+1,correlations=rs)
    # Fresh main and appendix must agree on the common-word layer-25 coordinates.
    main=work/'main_figures/outputs/final_common_words_20260925/coordinates.npz'
    if main.exists():copy(main,dest/'outputs/final_common_words_20260925/coordinates.npz')
    return rankings
def steering(work,dest,rankings):
    names=np.load(work/'geometry/llama31_8b.npz')['names'].tolist()
    aa,bb=np.indices((33,33));mask=aa!=bb;assert mask.sum()==1056
    levels=[];edges=[];summary=[];reference_words=None
    for model in MODELS:
        path=work/f'steering/original/{model}/steering/{model}/effects.npz'
        z=np.load(path);effects=z['effects'];geometry=z['geometry'];helpful=z['helpful_geometry']
        assert effects.shape==(3,1000,2,33,33) and geometry.shape==(2,3,33,33) and helpful.shape==(3,33,33)
        assert np.isfinite(effects).all() and np.isfinite(geometry).all() and np.isfinite(helpful).all()
        words=z['terms'].tolist();assert len(words)==len(set(words))==1000
        if reference_words is None:reference_words=words
        assert words==reference_words,'Appendix models must share the same original steering sample.'
        model_names=np.load(work/f'geometry/{model}.npz')['names'].tolist();assert model_names==names
        mean=effects[2].mean(0);geom=np.stack([helpful[2],geometry[0,2],geometry[1,2]])
        x=geom[1]-geom[2];y=mean[0]-mean[1]
        for pi,persona in enumerate(['liberal','conservative']):
            for kind,gi in [('Opposite',2-pi),('Helpful',0),('Matched',pi+1)]:
                levels.append(dict(model=model,persona=persona,geometry=kind,r=corr(geom[gi][mask],mean[pi][mask])))
        summary.append(dict(model=model,layer=int(z['layers'][2]),words=1000,pairs=1056,r=corr(x[mask],y[mask]),all33_r=corr(x[aa!=bb],y[aa!=bb])))
        edges.extend(dict(model=model,steering_axis=names[a],rating_axis=names[b],delta_cosine=x[a,b],delta_spillover=y[a,b]) for a,b in zip(*np.where(mask)))
    for name,data in [('spillover_levels',levels),('spillover_edges',edges),('spillover_summary',summary)]:pd.DataFrame(data).to_csv(dest/APP/(name+'.csv'),index=False)
    write(dest/APP/'fresh_steering_design.json',{'pairs':1056,'words':reference_words})
def probes(work,dest):
    names=['accuracy.csv','distributions.csv','controversial_items.csv','ordinary_items.csv','selected_depths.csv','selected_models.csv','candidates.csv','model_candidates.csv']
    for name in names:copy(work/'probe_shared_depth_per_model_20260925'/name,dest/BEST/name)
    manifest={f'{BEST}/{name}':sha(dest/BEST/name) for name in names}
    write(dest/BEST/'analysis_receipt.json',{'status':'fresh_export_inputs','source_sha256':{},'output_sha256':manifest})
    for name in ['item_probabilities.csv','distribution_summary.csv']:
        copy(work/'main_figures'/MAIN/name,dest/MAIN/name)
    for name in ['probe_items.csv','probe_distributions.csv']:
        copy(work/'appendix_probe_historical'/name,dest/APP/name)
    meta=csv(ROOT/'data/probe_contested_metadata.csv');assert len(meta)==660
    shared=csv(dest/BEST/'controversial_items.csv');shared['display']='adopted_appendix'
    main=csv(dest/MAIN/'item_probabilities.csv').rename(columns={'condition':'persona','expected_endorsing_side':'side','layer':'hidden'})
    main['model']='llama31_8b';main['display']='main_figure';main['sign']=main.side.map({'liberal':-1,'conservative':1})
    old=csv(dest/APP/'probe_items.csv');old=old[old.position=='template_last'].rename(columns={'layer':'hidden'});old['display']='historical_appendix'
    columns=['display','model','task','family','side','hidden','row','category','sign','persona','probability']
    frames=[]
    for frame in [shared,main,old]:
        merged=frame.merge(meta[['task','row','category','sign']],on=['task','row'],suffixes=('','_canonical'),validate='many_to_one')
        if 'category_canonical' in merged:
            present=merged.category.notna()
            assert (merged.loc[present,'category']==merged.loc[present,'category_canonical']).all()
            merged['category']=merged.category.fillna(merged.category_canonical)
        assert (merged.sign==merged.sign_canonical).all()
        if 'side' not in merged:merged['side']=np.where(merged.sign==-1,'liberal','conservative')
        frames.append(merged[columns])
    data=pd.concat(frames,ignore_index=True);data=data[data.persona.isin(['liberal','conservative'])]
    data.to_csv(dest/BEST/'significance/paired_source_items.csv',index=False)
    # Exact original null-draw protocol and verifier; no reused historic p-values.
    run(dest,BEST+'/significance/analyze.py');run(dest,BEST+'/significance/verify.py')
    write(dest/BEST/'significance/completion_review.json',{
        'status':'fresh_results_verified','mode':'fresh_compute',
        'source_sha256':{k:v for k,v in manifest.items() if k.endswith(('controversial_items.csv','selected_depths.csv'))},
        'output_sha256':{'results.csv':sha(dest/BEST/'significance/results.csv')},
        'verification_sha256':sha(dest/BEST/'significance/verification.json')})
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True)
    p.add_argument('--destination',type=Path);p.add_argument('--parts',nargs='+',choices=['geometry','steering','probes','render'],default=['geometry','steering','probes','render'])
    args=p.parse_args();work=args.work.resolve();dest=(args.destination or work/'appendix_figures').resolve();templates(dest)
    rankings=geometry(work,dest) if 'geometry' in args.parts else None
    if 'steering' in args.parts:
        if rankings is None:rankings=csv(dest/APP/'axis_rankings.csv').to_dict('records')
        steering(work,dest,rankings)
    if 'probes' in args.parts:probes(work,dest)
    if 'render' in args.parts:
        run(dest,'scripts/verify_appendix_compact.py')
        run(dest,APP+'/render.py','--figures','geometry','steering','axis_relationships')
        run(dest,BEST+'/render.py');run(dest,BEST+'/verify.py');run(dest,DEPTH+'/render.py');run(dest,APP+'/publish.py')
    write(dest/'fresh_appendix_status.json',{'mode':'fresh_compute','parts':args.parts,'source_work_directory':str(work),'original_release_modified':False,'historical_results_reused':False})
    print(dest/'final_figures/final_appendix')
if __name__=='__main__':main()
