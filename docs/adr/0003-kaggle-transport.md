# ADR 0003: Private Kaggle dataset as the source transport; no credentials on Kaggle

Date: 2027-01-01 · Status: accepted

## Context

GPU validation runs in Kaggle notebooks because they provide two T4 GPUs per session.
The repository is private. Notebooks must not hold GitHub or Kaggle credentials.

## Decision

The runner snapshots the working tree with `git archive`, uploads it as a new version of
a private Kaggle dataset owned by the same account that runs the notebook, and attaches
that dataset to the notebook. Results travel back through the notebook's output files
via the Kaggle API. Notebooks have internet access for toolchain installation only.

## Consequences

Each account owns one source dataset and one notebook. Uploading a snapshot costs a few
seconds for a repository of this size. Nothing in the notebook can write to GitHub.
