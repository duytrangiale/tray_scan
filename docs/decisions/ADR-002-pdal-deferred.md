# ADR-002: Defer PDAL Python Bindings

**Status:** Accepted, deferred — revisit if a lesson specifically needs PDAL
**Date:** 2026-08-12

## Context

The guide (section 5, section 6) lists PDAL as core tooling: production
point-cloud ETL, chunked LAZ handling, and the `filters.smrf` ground
classifier used as an alternative in L3.1. `pip install pdal python-pdal`
was attempted as part of the base environment setup.

## What happened

1. PDAL's Python bindings are a compiled extension against the native
   PDAL C++ library — pip cannot provide that library itself. Ubuntu
   22.04's `apt` universe repo has `pdal`/`libpdal-dev` at version
   `2.3.0+ds-2ubuntu4` (installed by hand, requires `sudo`).
2. The current PyPI `pdal` package (3.5.5) requires PDAL C++ >= 2.7 at
   CMake config time — incompatible with the apt version.
3. Pinning `pdal==2.3.0` "succeeded" but produced a pure-Python stub wheel
   with no compiled extension (`ImportError: cannot import name
   'libpdalpython'` on first use) — silently broken, not actually usable.
4. Pinning `pdal==2.3.7` (the newest 2.3.x release, matched to the apt
   PDAL major.minor) attempted a real compile and failed with genuine
   errors: its generated `libpdalpython.cxx` calls NumPy C-API symbols
   (`PyDataType_ELSIZE`, `PyArray_MultiIter_NUMITER`, etc.) that don't
   exist in the form this ~2021-era binding code expects under NumPy 2.x.
   This project's NumPy is 2.2.6, required by `opencv-python-headless`,
   `torch`, and `open3d` — all of which are load-bearing. Downgrading
   NumPy to satisfy a five-year-old PDAL binding release is the wrong
   trade.

This is a real ecosystem version mismatch (old PDAL C++ in Ubuntu 22.04's
repo x new PDAL Python binding releases x NumPy 2.x), not a mistake in the
install steps, and not something a different pip flag fixes.

## Decision

Skip `pdal`/`python-pdal` for now. `laspy` (already installed, chunked
reading verified) covers everything Phase 1's L1.2 build explicitly
requires — chunked LAS/LAZ reading with a memory cap. `scripts/check_env.py`
treats PDAL as optional and reports its absence without failing the
overall check.

## Consequences

- If a later lesson specifically needs a PDAL-only feature (e.g.
  `filters.smrf` progressive morphological ground filtering in L3.1, or a
  PDAL pipeline JSON for production-style ETL), the options at that point
  are: (a) build PDAL >= 2.7 from source against this environment's NumPy,
  (b) use a conda/mamba environment just for that PDAL step and hand off
  data as `.npz`/`.laz` files, or (c) implement the specific filter needed
  (e.g. SMRF) directly rather than depending on the PDAL binary. Cross
  that bridge if and when it is actually blocking a lesson.
- `filters.smrf`'s underlying algorithm (Pingel et al. 2013, cited in the
  guide) is implementable directly if needed — RANSAC-plane ground removal
  is the primary method in L3.1 regardless, so this is not currently
  blocking anything.
