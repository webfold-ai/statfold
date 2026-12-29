# Statfold API: self-host

Real caller-supplied descriptive statistics, not a fixed public synthetic demo. The Worker calls the Rust Statfold library's Moments and DdSketch; the same WASM artifact runs on actual standalone Workerd, without Cloudflare account or remote services. Independent operator authentication only; this host is **not** the hosted Webfold SaaS/Payments/Ory service, does not mint product tenant credentials and does not retain input or results. Expose a hosted SaaS route only after the actual Webfold auth and entitlement façade qualifies independently.

## 1. Build from this repository

Rust with the `wasm32-unknown-unknown` target, Node (for the test), wasm-bindgen CLI 0.2.131 and standalone Workerd 1.20261217.1. No extra dependencies in the Statfold library itself; the separate API workspace locks its serialization/constant-time/wasm dependencies. Install the tools in an environment you control:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.131 --locked
npm install -g workerd@1.20261217.1
cd service
cargo test --locked
sh build.sh
node local.test.mjs
```

For a locally installed CLI, use `WASM_BINDGEN=/path/to/wasm-bindgen` or `WORKERD=/path/to/workerd`. The service uses the tested compatibility date 2026-12-17; qualify a newer target with the same runtime tests before updating. The build script generates the WASM and JS glue; generated artifacts do not belong in Git.

## 2. Run an independent local service

Generate an exclusive random operator token, not a password or customer API key. Use a private file **outside source control**, with no trailing newline. The runtime rejects missing/weak formatted secrets. No token or request content logging.

```sh
umask 077
openssl rand -hex 32 | tr -d '\n' > "$HOME/.statfold-api.token"
STATFOLD_API_TOKEN_FILE="$HOME/.statfold-api.token" sh run-local.sh
# Local only: http://127.0.0.1:8787
```

The shell launcher uses standalone Workerd, a private ephemeral config directory and token binding, cleans up on exit, and defaults to loopback. The bearer is checked in constant time after fixed-length validation. This is one operator invocation boundary, not multi-tenant IAM. For a private network container explicitly set `STATFOLD_PRIVATE_NETWORK_LISTEN=1` and `STATFOLD_LISTEN=0.0.0.0:8787`; terminate TLS at your controlled proxy and rate-limit authenticated callers. Do not transmit an operator token over an untrusted plaintext network. Workerd is not a hardened sandbox; this service executes no submitted code or arbitrary outbound requests.

```sh
curl -fsS http://127.0.0.1:8787/health
# Pass the secret via curl's stdin config rather than its argv; keep shell tracing off.
printf 'header = "Authorization: Bearer %s"\n' "$(cat "$HOME/.statfold-api.token")" |
  curl -fsS --config - -H 'Content-Type: application/json' \
  --data '{"values":[1,2,null,3,4,5],"quantiles":[0.1,0.5,0.9]}' \
  http://127.0.0.1:8787/v1/summary
printf 'header = "Authorization: Bearer %s"\n' "$(cat "$HOME/.statfold-api.token")" |
  curl -fsS --config - -H 'Content-Type: application/json' \
  --data '{"a":[1,2,null,3],"b":[4,5]}' \
  http://127.0.0.1:8787/v1/merge
```

### API contract

`GET /contract.json` provides the discovery contract; health reports non-sensitive readiness.

- `POST /v1/summary`: strict JSON `values` array, optional `quantiles` probability list (default median). Max 4096 observations, 16 quantiles. Null counts as missing; finite f64 values only, absolute magnitude ≤1e100. Mean, sample variance (n-1), standard deviation, SEM; absent statistics are null. Quantile estimates use native DdSketch alpha=.01 and floor rank; sub-1e-300 magnitudes collapse to zero (not exact or universal relative-error guarantee). No causal inference or calibrated predicted accuracy.
- `POST /v1/merge`: strict JSON separate `a`/ `b` arrays, 4096 total observations; each group requires at least one finite value. Native merge and removal of B; recovered A verified with the declared (1e-8) mixed absolute/relative tolerance, not bit equality. A numerically unconfirmed result refuses with 422.
- Max JSON envelope 128 KiB. Unknown/duplicate fields, oversized input, nonfinite numbers, invalid quantile probabilities, unsupported query parameters or content encoding and cross-origin browser requests refuse. No input persistence, telemetry payload, application action or tenant-scoped claim. 400 invalid, 401 missing/incorrect token, 403 origin refused, 413 body cap, 422 unconfirmed numeric result, 503 unconfigured/unavailable.

## 3. Cloudflare Workers in your own account

The same built ES module and WASM are the Worker entrypoint. Use your own Cloudflare account and explicitly chosen public route or custom domain. Default example is inert (workers.dev and previews false, no routes); no canonical Webfold environment reused. Keep independent operator auth secrets in your account. Before deployment verify account/plan limits and configure your TLS, WAF/rate limit, telemetry retention and route:

```sh
cp wrangler.example.jsonc wrangler.jsonc # ignored local config
# Add your own approved route/domain to wrangler.jsonc, not the upstream service.
# When explicitly ready to configure your own account:
wrangler secret put STATFOLD_API_TOKEN --config wrangler.jsonc < "$HOME/.statfold-api.token"
wrangler deploy --dry-run --config wrangler.jsonc
# Only after reviewing the result and approving deployment:
# wrangler deploy --config wrangler.jsonc
```

Check health plus admitted, refused and oversized requests against your own HTTPS origin. Workerd local test establishes runtime behavior; remote Cloudflare deployment, plan CPU limits, load/traffic caps, and remote metrics are not established here. Do not make a free-tier throughput promise. See [Worker secrets](https://developers.cloudflare.com/workers/configuration/secrets/) and [Worker self-host runtime](https://github.com/cloudflare/workerd).

## 4. Docker / Kubernetes

After building locally, the Dockerfile packages the real generated modules and pinned Workerd executable. It starts the same local launcher, runs unprivileged and expects a read-only mounted token file; no secret baked into image.

```sh
docker build -t statfold-api:local .
docker run --rm --read-only --tmpfs /tmp:rw,noexec,nosuid,size=64m \
  --user "$(id -u):$(id -g)" -p 127.0.0.1:8787:8787 \
  --mount "type=bind,src=$HOME/.statfold-api.token,dst=/run/secrets/statfold-token,readonly" \
  statfold-api:local
```

For Kubernetes, build/push an image you own, set its immutable digest in `kubernetes.example.yaml` (replace local image placeholder), then create your Secret in the chosen isolated namespace and review the manifest:

```sh
kubectl -n YOUR_NAMESPACE create secret generic statfold-api-token --from-file=token="$HOME/.statfold-api.token"
kubectl -n YOUR_NAMESPACE apply --dry-run=server -f kubernetes.example.yaml
# Operator-reviewed cluster apply only when ready:
# kubectl -n YOUR_NAMESPACE apply -f kubernetes.example.yaml
kubectl -n YOUR_NAMESPACE port-forward service/statfold-api 8787:8787
```

The manifest is private ClusterIP, no Ingress, no service account token, read-only filesystem, resource bounds, restricted namespace pod ingress, deny egress. NetworkPolicy requires enforcement by your CNI; label only intended caller pods, and add a private TLS/rate-limiting ingress explicitly before remote access. Docker image build and actual Kubernetes cluster tests were not executed during this source qualification.

## Verification

Exact Statfold source main 5ae5dbee84ee8d5b94fec639e6e9951e1ed849d4. Native library 64/64; native API 4/4; locked release WASM build and actual local standalone Workerd HTTP 20/20. Covers distinct caller inputs, null/missing, native moments/quantiles/merge, authorization, weak secret refusal, limit/duplicate/unknown fields, and no cross-request retained state. Actual local runtime 2026-12-17; no remote deployment or customer records. The numerical test tolerances follow the existing core's documented floating-point bounds; no benchmark, business decision, policy/authorization or commercial entitlement claim. Docker/Kubernetes specifications are source-only, no actual infrastructure provisioned.

Self-hosting workflow follows the practical clone, configure private secrets, build, test and explicit operator deployment model of [BugDrop's guide](https://bugdrop.dev/docs/self-hosting), without reusing its app, secrets or deployment defaults.

Shared admission follow-up: exact Servelet operator token pin
`319e58066fa8205ced4f3d61f361b91c8a6e7ec9`. Existing independent operator
contract is unchanged. Worker bounds the string ABI before WASM admission
and never logs or retains credentials. Locked native adapter remains 4/4;
fresh locked WASM built and actual local Workerd passes 22/22, including
overlong and combined credential refusal. New WASM SHA-256
`5ed5f4c74b3d64eb74a7235919b598039bdf52c494d8f424ef31602e03fc5242`.
