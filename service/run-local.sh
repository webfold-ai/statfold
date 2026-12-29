#!/bin/sh
set -eu
cd "$(dirname "$0")"
: "${STATFOLD_API_TOKEN_FILE:?set the operator token file}"
test -r "$STATFOLD_API_TOKEN_FILE"
test "$(wc -c < "$STATFOLD_API_TOKEN_FILE" | tr -d ' ')" = 64
grep -Eq '^[0-9a-f]{64}$' "$STATFOLD_API_TOKEN_FILE"
WORKERD=${WORKERD:-workerd}
ADDRESS=${STATFOLD_LISTEN:-127.0.0.1:8787}
# A remotely reachable listen address requires a separate explicit operator
# choice and external TLS/rate-limit/reachability controls.
case "$ADDRESS" in 127.0.0.1:*) ;; *) test "${STATFOLD_PRIVATE_NETWORK_LISTEN:-}" = 1;; esac
umask 077
run_dir=$(mktemp -d)
pid=""
cleanup(){ if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || :; wait "$pid" 2>/dev/null || :; fi; rm -rf "$run_dir"; }
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
mkdir "$run_dir/web"
cp build/worker.mjs build/statfold_api_bg.wasm "$run_dir/"
cp build/web/statfold_api.js "$run_dir/web/"
cp workerd.capnp "$run_dir/workerd.capnp"
cp "$STATFOLD_API_TOKEN_FILE" "$run_dir/api-token"
"$WORKERD" serve "$run_dir/workerd.capnp" --socket-addr "api=$ADDRESS" &
pid=$!
wait "$pid"
