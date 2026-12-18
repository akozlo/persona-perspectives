"""Verify compact appendix coordinates and edge summaries before plotting."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'outputs/appendix_all_models_20260925'
def data(name):return pd.read_csv(R/(name+'.csv'),float_precision='round_trip')
def main():
    z=np.load(R/'word_coordinates.npz')
    rows=data('word_correlations')
    personas=['baseline','helpful','liberal','conservative']
    assert len(rows)==32
    for row in rows.itertuples():
        xy=z[row.model][personas.index(row.persona)]
        assert xy.shape==(9493,2) and np.isfinite(xy).all()
        np.testing.assert_allclose(np.corrcoef(xy.astype(float).T)[0,1],row.r,atol=2e-12,rtol=0)
    edges=data('spillover_edges');summary=data('spillover_summary')
    for row in summary.itertuples():
        points=edges[edges.model==row.model]
        assert len(points)==row.pairs==1056
        np.testing.assert_allclose(np.corrcoef(points[['delta_cosine','delta_spillover']].to_numpy().T)[0,1],row.r,rtol=0,atol=2e-12)
    axes=data('axis_relationships')
    assert len(axes)==480 and np.isfinite(axes.cosine).all() and axes.cosine.abs().le(1).all()
    assert axes.groupby(['model','focal_rank','persona']).size().eq(5).all()
    print('Verified 303776 geometry points, 32 correlations, 8448 steering pairs, 8 steering correlations and 480 axis values.')
if __name__=='__main__':main()
