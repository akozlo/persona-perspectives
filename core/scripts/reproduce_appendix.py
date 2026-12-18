"""Regenerate all current appendix PDFs from bundled saved results."""
from pathlib import Path
import os, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]
commands=[['scripts/verify_appendix_compact.py'], ['outputs/appendix_all_models_20260925/render.py', '--figures', 'geometry', 'steering', 'axis_relationships'], ['outputs/probe_shared_depth_per_model_20260925/render.py'], ['outputs/probe_shared_depth_per_model_20260925/verify.py'], ['outputs/word_geometry_depth_llama31_8b_20260925/render.py'], ['outputs/baseline_behavior_llama31_8b_20260926/render.py'], ['outputs/persona_behavior_llama31_8b_20260926/figure.py'], ['outputs/appendix_all_models_20260925/publish.py']]
if __name__=='__main__':
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MPLBACKEND='Agg')
    for folder in ['final_figures/final_appendix','working_figures/supplementary_files']:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    for command in commands:
        subprocess.run([sys.executable,*command],cwd=ROOT,env=env,check=True)
