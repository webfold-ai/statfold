#!/bin/sh
set -eu
cd "$(dirname "$0")"
CARGO=${CARGO:-cargo}
WASM_BINDGEN=${WASM_BINDGEN:-wasm-bindgen}
[ "$("$WASM_BINDGEN" --version)" = "wasm-bindgen 0.2.131" ]
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-"$PWD/target"}
"$CARGO" build --locked --release --target wasm32-unknown-unknown
mkdir -p build/web
"$WASM_BINDGEN" --target web --no-typescript --out-dir build/web "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/statfold_api.wasm"
cp build/web/statfold_api_bg.wasm build/statfold_api_bg.wasm
cp worker.mjs build/worker.mjs
sha256sum build/statfold_api_bg.wasm build/worker.mjs
