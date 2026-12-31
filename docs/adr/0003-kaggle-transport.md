# ADR 0003: Private Kaggle dataset as the source transport; no credentials on Kaggle

Date: 2027-01-01 · Status: accepted

## Context

GPU validation runs in Kaggle notebooks because they provide two T4 GPUs per session.
The repository is private. Notebooks must not hold GitHub or Kaggle credentials.

## Decision

The runner snapshots the committed tree, uploads it as a new private Kaggle dataset
owned by the same account that runs the notebook, and attaches that dataset to the
notebook. Results travel back through the notebook's output files via the Kaggle API.
Notebooks have internet access for toolchain installation and for the pinned download
of the SQLite amalgamation used as a benchmark input.

## Consequences

Each run has its own dataset and the runner deletes it after the run. A kernel pushed
moments after a dataset version attached the previous version in practice, so one
dataset per account made it possible to test stale code; the notebook also records the
snapshot's identity (`SNAPSHOT.json`: run id, commit, content checksum) and the runner
fails the run when it does not match. Nothing in the notebook can write to GitHub.
