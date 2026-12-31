#!/bin/sh
# Installs rustup with a minimal profile into $CARGO_HOME/$RUSTUP_HOME (defaults below).
set -eu
export CARGO_HOME="${CARGO_HOME:-/root/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-/root/.rustup}"
curl -sSf --max-time 120 https://sh.rustup.rs -o /tmp/rustup-init.sh
sh /tmp/rustup-init.sh -y --no-modify-path --profile minimal --default-toolchain none
