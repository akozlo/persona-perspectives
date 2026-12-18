"""Reuse verified projections exactly; restrict objects without changing axes."""
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .analysis import csv_rows
from .common import ROOT, code_hashes, environment, sha256, write_json


def unigram_subset(source, output):
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f'Use a new output directory: {output}')
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Source run is incomplete')
    for name, digest in manifest['outputs_sha256'].items():
        if sha256(source / name) != digest:
            raise ValueError(f'Source output hash mismatch: {name}')
    for name in ('axes.json', 'terms.json'):
        if sha256(ROOT / 'inputs' / name) != manifest['inputs_sha256'][name]:
            raise ValueError('Frozen input hash mismatch')
    axes = json.loads((ROOT / 'inputs/axes.json').read_text())['axes']
    terms = json.loads((ROOT / 'inputs/terms.json').read_text())
    anchors = {t for a in axes for pair in a['pairs'] for t in pair}
    expected = {r['term']: r for r in terms if not r['is_bigram'] and r['term'] not in anchors
                and (manifest['include_stops'] or not r['is_stop'])}
    if len(expected) < 2:
        raise ValueError('Too few unigram objects')
    names = [a['name'] for a in axes]
    dataset = ds.dataset(source / 'projections.parquet')
    output.mkdir(parents=True)
    correlations, row_count = [], 0
    temporary = output / 'projections.partial.parquet'
    with pq.ParquetWriter(temporary, dataset.schema, compression='zstd') as writer:
        for pooling, layer, persona in itertools.product(manifest['poolings'], manifest['layers'], manifest['config']['personas']):
            table = dataset.to_table(filter=(ds.field('model') == manifest['config']['model'])
                                     & (ds.field('pooling') == pooling) & (ds.field('layer') == layer)
                                     & (ds.field('persona') == persona) & ~ds.field('is_bigram'))
            observed = table.column('term').to_pylist()
            if len(observed) != len(set(observed)) or set(observed) != set(expected):
                raise ValueError(f'Unigram identities mismatch: {pooling}/{layer}/{persona}')
            for r in table.select(['term', 'is_bigram', 'is_stop']).to_pylist():
                if r['is_bigram'] != expected[r['term']]['is_bigram'] or r['is_stop'] != expected[r['term']]['is_stop']:
                    raise ValueError('Term annotations mismatch')
            x = np.column_stack([table.column(n + '_projection').to_numpy() for n in names]).astype(np.float64)
            if not np.isfinite(x).all():
                raise ValueError('Nonfinite projections')
            centered = x - x.mean(axis=0)
            products = centered.T @ centered
            norms = np.sqrt(np.diag(products))
            for i, j in itertools.combinations(range(len(names)), 2):
                denominator = norms[i] * norms[j]
                correlations.append(dict(model=manifest['config']['model'], pooling=pooling, layer=layer,
                                         persona=persona, axis_a=names[i], axis_b=names[j], n_terms=len(x),
                                         pearson_r=float(products[i, j] / denominator) if denominator > 0 else ''))
            writer.write_table(table)
            row_count += len(x)
            print(f'{persona}/{pooling}/layer {layer}: {len(x):,} unigram projections', flush=True)
    temporary.replace(output / 'projections.parquet')
    for name in ('axes', 'axis_cosines.csv', 'cross_persona_cosines.csv'):
        if (source / name).is_dir():
            shutil.copytree(source / name, output / name)
        else:
            shutil.copyfile(source / name, output / name)
    csv_rows(output / 'projection_correlations.csv', list(correlations[0]), correlations)
    result = {**manifest, 'include_bigrams': False, 'objects_per_cell': len(expected), 'projection_rows': row_count,
              'environment': environment(), 'code_sha256': code_hashes(),
              'derivation': {'operation': 'Unigram subset; scores unchanged; correlations recomputed; all anchors retained',
                             'source_run': str(source.resolve()), 'source_manifest_sha256': sha256(source / 'manifest.json'),
                             'source_objects_per_cell': manifest['objects_per_cell']}}
    result['outputs_sha256'] = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob('*')) if p.is_file()}
    write_json(output / 'manifest.json', result)
    print(f'Complete: {row_count:,} unigram rows; axes and axis cosines copied unchanged', flush=True)
    return result
