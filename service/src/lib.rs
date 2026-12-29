//! Bounded, stateless data-plane API over the actual Statfold library.
//! No identity claims, storage, model execution or authorization decisions.
#![forbid(unsafe_code)]
use serde::Deserialize;
use serde_json::{json, Value};
use statfold::{DdSketch, Moments};
use subtle::ConstantTimeEq;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen::prelude::*;

pub const MAX_BODY: usize = 128 * 1024;
pub const MAX_VALUES: usize = 4096;
const ALPHA: f64 = 0.01;
const MAX_MAGNITUDE: f64 = 1e100;

// Independent operator API token only. Exactly 32 random bytes encoded as
// lowercase hex; format checks do not prove entropy, so generate securely.
// No signed identity or cross-workspace/customer authorization is inferred.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn authorize(secret: &str, authorization: &str) -> u8 {
    let s = secret.as_bytes();
    if s.len() != 64
        || !s
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
        || s.iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>()
            .len()
            < 8
        || (1..=32).any(|period| 64 % period == 0 && (period..64).all(|i| s[i] == s[i % period]))
    {
        return 0; // service not configured
    }
    let Some(token) = authorization.strip_prefix("Bearer ") else {
        return 2;
    };
    if token.len() != 64 || !bool::from(s.ct_eq(token.as_bytes())) {
        return 2;
    }
    1
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub struct ApiReply {
    status: u16,
    body: String,
}
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
impl ApiReply {
    pub fn status(&self) -> u16 {
        self.status
    }
    pub fn body(&self) -> String {
        self.body.clone()
    }
}
fn reply(status: u16, value: Value) -> ApiReply {
    ApiReply {
        status,
        body: value.to_string(),
    }
}
fn refusal(status: u16, code: &str) -> ApiReply {
    reply(status, json!({"error":code}))
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SummaryInput {
    values: Vec<Option<f64>>,
    #[serde(default = "default_quantiles")]
    quantiles: Vec<f64>,
}
fn default_quantiles() -> Vec<f64> {
    vec![0.5]
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MergeInput {
    a: Vec<Option<f64>>,
    b: Vec<Option<f64>>,
}

fn valid(xs: &[Option<f64>]) -> bool {
    !xs.is_empty()
        && xs.len() <= MAX_VALUES
        && xs
            .iter()
            .flatten()
            .all(|x| x.is_finite() && x.abs() <= MAX_MAGNITUDE)
}
fn fold(xs: &[Option<f64>]) -> Moments {
    let mut m = Moments::new();
    for x in xs {
        m.push(x.unwrap_or(f64::NAN));
    }
    m
}
fn describe(m: &Moments) -> Option<Value> {
    let vals = [m.mean(), m.variance(), m.std_dev(), m.sem()];
    if vals.iter().flatten().any(|x| !x.is_finite()) || m.variance().is_some_and(|x| x < 0.0) {
        return None;
    }
    Some(
        json!({"count":m.n(),"missing":m.missing(),"mean":vals[0],"sample_variance":vals[1],
      "standard_deviation":vals[2],"standard_error":vals[3]}),
    )
}
fn close(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-8 * a.abs().max(b.abs()).max(1.0)
        }
        _ => false,
    }
}
#[cfg_attr(target_arch = "wasm32", wasm_bindgen)]
pub fn invoke(path: &str, body: &[u8]) -> ApiReply {
    if body.is_empty() || body.len() > MAX_BODY {
        return refusal(413, "body_limit");
    }
    match path {
        "/v1/summary" => {
            let Ok(input) = serde_json::from_slice::<SummaryInput>(body) else {
                return refusal(400, "invalid_input");
            };
            if !valid(&input.values)
                || input.quantiles.len() > 16
                || input
                    .quantiles
                    .iter()
                    .any(|q| !q.is_finite() || !(0.0..=1.0).contains(q))
            {
                return refusal(400, "invalid_input");
            }
            let m = fold(&input.values);
            let Some(summary) = describe(&m) else {
                return refusal(422, "numeric_result_unconfirmed");
            };
            let mut quantiles = Vec::new();
            if !input.quantiles.is_empty() {
                let mut sketch = DdSketch::new(ALPHA);
                for x in &input.values {
                    if let Some(x) = x {
                        sketch.insert(*x);
                    }
                }
                if sketch.count() != m.n() {
                    return refusal(422, "numeric_result_unconfirmed");
                }
                for q in input.quantiles {
                    let x = sketch.quantile(q);
                    if (m.n() > 0 && x.is_none()) || x.is_some_and(|v| !v.is_finite()) {
                        return refusal(422, "numeric_result_unconfirmed");
                    }
                    quantiles.push(json!({"q":q,"value":x}));
                }
            }
            reply(
                200,
                json!({"operation":"summary","statistics":summary,"rows":input.values.len(),
                "quantiles":quantiles,"quantile_method":"ddsketch_floor_rank","relative_error_alpha":ALPHA,
                "near_zero_clamp":1e-300,"retained":false}),
            )
        }
        "/v1/merge" => {
            let Ok(input) = serde_json::from_slice::<MergeInput>(body) else {
                return refusal(400, "invalid_input");
            };
            if !valid(&input.a) || !valid(&input.b) || input.a.len() + input.b.len() > MAX_VALUES {
                return refusal(400, "invalid_input");
            }
            let a = fold(&input.a);
            let b = fold(&input.b);
            if a.n() == 0 || b.n() == 0 {
                return refusal(422, "finite_groups_required");
            }
            let mut merged = a;
            merged.merge(&b);
            let Some(rest) = merged.unmerge(&b) else {
                return refusal(422, "numeric_complement_unconfirmed");
            };
            if rest.n() != a.n()
                || rest.missing() != a.missing()
                || !close(rest.mean(), a.mean())
                || !close(rest.variance(), a.variance())
            {
                return refusal(422, "numeric_complement_unconfirmed");
            }
            let (Some(a), Some(b), Some(merged), Some(rest)) = (
                describe(&a),
                describe(&b),
                describe(&merged),
                describe(&rest),
            ) else {
                return refusal(422, "numeric_result_unconfirmed");
            };
            reply(
                200,
                json!({"operation":"merge","a":a,"b":b,"merged":merged,"complement":rest,
                "complement_verified":true,"verification_tolerance":1e-8,"retained":false}),
            )
        }
        _ => refusal(404, "not_found"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TOKEN: &str = "0123456789abcdef0fedcba98765432113579bdf2468ace0a1b2c3d4e5f60718";
    #[test]
    fn token_admission() {
        assert_eq!(authorize("", ""), 0);
        assert_eq!(authorize("short", ""), 0);
        assert_eq!(authorize(&"a".repeat(64), ""), 0);
        assert_eq!(authorize(TOKEN, ""), 2);
        assert_eq!(authorize(TOKEN, &format!("Bearer {TOKEN}")), 1);
        assert_eq!(authorize(TOKEN, &format!("Bearer {}", "f".repeat(64))), 2);
        assert_eq!(authorize(TOKEN, &format!("bearer {TOKEN}")), 2);
    }
    fn call(path: &str, v: Value) -> (u16, Value) {
        let r = invoke(path, &serde_json::to_vec(&v).unwrap());
        (r.status(), serde_json::from_str(&r.body()).unwrap())
    }
    #[test]
    fn actual_summary_counts_null_and_quantile() {
        let (status, v) = call(
            "/v1/summary",
            json!({"values":[1,2,null,3,4,5],"quantiles":[0,0.5,1]}),
        );
        assert_eq!(status, 200);
        assert_eq!(v["rows"], 6);
        assert_eq!(v["statistics"]["count"], 5);
        assert_eq!(v["statistics"]["missing"], 1);
        assert_eq!(v["statistics"]["mean"], 3.0);
        assert_eq!(v["statistics"]["sample_variance"], 2.5);
        for (i, expected) in [1.0, 3.0, 5.0].into_iter().enumerate() {
            let x = v["quantiles"][i]["value"].as_f64().unwrap();
            assert!(
                (x - expected).abs() / expected <= ALPHA + 1e-12,
                "{x} vs {expected}"
            );
        }
        assert_eq!(v["retained"], false);
    }
    #[test]
    fn actual_merge_removes_part() {
        let (s, v) = call("/v1/merge", json!({"a":[1,2,null,3],"b":[4,5,null]}));
        assert_eq!(s, 200);
        assert_eq!(v["merged"]["mean"], 3.0);
        assert_eq!(v["merged"]["sample_variance"], 2.5);
        assert_eq!(v["complement"]["count"], 3);
        assert_eq!(v["complement"]["missing"], 1);
        assert_eq!(v["complement"]["mean"], 2.0);
        assert_eq!(v["complement"]["sample_variance"], 1.0);
    }
    #[test]
    fn absent_and_invalid_are_distinct() {
        let (s, v) = call("/v1/summary", json!({"values":[null,null]}));
        assert_eq!(s, 200);
        assert_eq!(v["statistics"]["count"], 0);
        assert_eq!(v["statistics"]["mean"], Value::Null);
        assert_eq!(v["quantiles"][0]["value"], Value::Null);
        for bad in [
            json!({"values":[]}),
            json!({"values":[1e101]}),
            json!({"values":[1],"quantiles":[1.1]}),
            json!({"values":[1],"rows":[2]}),
            json!({"values":vec![1;4097]}),
        ] {
            assert_eq!(call("/v1/summary", bad).0, 400)
        }
        assert_eq!(
            invoke("/v1/summary", br#"{"values":[1],"values":[2]}"#).status(),
            400
        );
        assert_eq!(
            invoke("/v1/summary", br#"{"values":[1e999]}"#).status(),
            400
        );
        assert_eq!(call("/v1/merge", json!({"a":[null],"b":[1]})).0, 422);
        assert_eq!(invoke("/v1/summary", &vec![0; MAX_BODY + 1]).status(), 413);
        assert_eq!(call("/other", json!({})).0, 404);
    }
}
