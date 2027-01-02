#!/bin/sh
# Build the Rust coordination core (ROADMAP 18.7 Phase 4 prototype).
# Produces rust/coordinator/target/release/libhg_coordinator.so, which the
# Python ctypes bridge (realesrgan/exec/coordinator.py) loads when present.
set -e
cd "$(dirname "$0")/../rust/coordinator"
cargo build --release
echo "built: $(pwd)/target/release/libhg_coordinator.so"
