using Workerd = import "/workerd/workerd.capnp";
const config :Workerd.Config = (
  services = [
    (name = "main", worker = (
      compatibilityDate = "2026-12-17",
      modules = [
        (name = "worker.mjs", esModule = embed "worker.mjs"),
        (name = "web/statfold_api.js", esModule = embed "web/statfold_api.js"),
        (name = "statfold_api_bg.wasm", wasm = embed "statfold_api_bg.wasm")
      ],
      bindings = [(name = "STATFOLD_API_TOKEN", text = embed "api-token")]
    ))
  ],
  sockets = [(name="api", address="127.0.0.1:8787", http=(), service="main")]
);
