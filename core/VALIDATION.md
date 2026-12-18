# What was tested

The release was tested outside the research repository in a newly installed
Python 3.9 CPU environment. The figure workflow rebuilds 14 PDFs containing 21
pages, including the six-page appendix compilation and the authored schematic.
It independently verifies its included data, numerical aggregations and source
hashes, and compares the rebuilt PDF text, fonts, sizes, layout and rasters.
In the original rendering environment, all 13 data-generated PDFs reproduce
exactly. The schematic is copied from its supplied vector artwork export.

PyPI's and Conda's FreeType builds differ. In the clean PyPI test, maximum text
displacement was 0.969 pt and maximum per-page mean absolute raster difference
was 1.603 on a 0–255 scale. Text, font identities and sizes matched. These
observed differences are covered by the explicit bounds in `run.py`; numerical
data comparisons do not use those visual tolerances.

The scientific adapters were also exercised with independent CPU tests:

- Fresh synthetic feature banks through the 9,493-word geometry calculation.
- All eight model extraction input contracts, containing 23,652 records each.
- Raw/word estimator and SAE feature/weight parity, grouped splits and test-label
  isolation. Run the supplied `python scientific/tests.py` to repeat these checks.
- The eight adopted shared-depth selections reproduced from relocated sweep
  fixtures. All 140 topic-paired comparisons and Holm corrections were recomputed
  and independently checked.
- All 72 behavioral fractions reproduced from 21,780 archived response rows.
  Generation and judge resumption were tested using mocked model/service calls.
- All six adopted CBOW axis/cosine matrices reconstructed exactly from saved
  vectors; depth export reproduced the adopted values within 5e-16. A real
  Gensim run on a small synthetic corpus exercised the ten-epoch schedule and
  epoch-five checkpoint. This small run is not scientific replication evidence.
- Fresh measurement-to-figure adapters and final assembly exercised using
  relocated measurement fixtures, without a cached-value fallback.

**The complete GPU/model/API experiment was not rerun while packaging this
release.** The full driver and input contracts are supplied, but their expensive
end-to-end execution remains to be performed by a user with the required model
access, hardware, corpora and provider credentials. The original Llama banks did
not record every runtime detail; fresh measurements are not promised to match
historical results bit for bit. Hosted judge versions and multithreaded training
can also change outputs.

`ANONYMITY_AUDIT.json` records the package scan. PDFs have empty author and date
metadata and no XMP/attachments. Known author/server identifiers, credentials,
Git history, local environments and job logs are excluded. Third-party font
attribution is preserved. The known-identifier scan cannot guarantee that the
research content itself is unlinkable to its authors.
