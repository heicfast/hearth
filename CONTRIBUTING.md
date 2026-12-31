# Contributing

1. Read `docs/MASTER_PROMPT.md`, `docs/QUALITY_POLICY.md` and `docs/SOP.md`. They are
   binding, not advisory.
2. Pick an item from `docs/ROADMAP.md` and write down its acceptance criteria first.
3. Work on a branch named `<milestone>/<topic>`. Write the failing test before the code
   wherever a test is possible.
4. Run `cargo run -p xtask -- gates` before every commit; nothing that fails a gate is
   merged. Changes to kernels are validated on a GPU through `tools/kaggle/run.py`.
5. Record a review in `docs/review/` with the findings of the five points of view listed
   in the quality policy and what was done about each.
6. Commit messages follow Conventional Commits and explain why the change is needed.

Code is written to the standard described in the quality policy: idiomatic, minimal,
measured. Comments explain reasons, not syntax. Nothing is copied from other projects.
