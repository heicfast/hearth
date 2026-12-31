# Security

## Secrets

No credential is stored in this repository, its history, its issues or its notebook
scripts. Kaggle tokens reach the Kaggle runner through `KAGGLE_API_TOKEN_<n>` in the
environment and reach GitHub Actions through repository secrets of the same names. The
runner refuses to upload any file that contains a credential pattern, and CI scans the
full history on every push.

If a token has been exposed anywhere, revoke it at the provider before doing anything
else, then replace the corresponding secret.

## Untrusted input

Hearth parses C source files. In the current state the inputs that reach the device are
bytes the host has read from disk; the kernels treat them as untrusted and never write
outside the buffers they are given. Every kernel writes a status word that the host
checks after synchronisation; the host never trusts a device-produced count without
bounds-checking it against the buffer it allocated.

## Supply chain

Dependencies are pinned in `Cargo.lock`, audited for advisories, licenses and sources by
`cargo deny` in CI, and kept to the minimum the build needs. Toolchains are pinned by
exact version in `rust-toolchain.toml` files. CUDA components are fetched from
NVIDIA's redistributable archives and verified against the SHA-256 in NVIDIA's manifest.

## Reporting a vulnerability

Open a private security advisory on the repository. Please do not open a public issue
for an exploitable defect.
