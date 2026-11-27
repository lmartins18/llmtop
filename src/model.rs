//! Polls a llama.cpp-style server: /health, /props, /slots and /metrics.
//! Anything a server doesn't offer is left empty rather than treated as an
//! error, so partial servers (or ones behind a proxy) still show what they can.

use std::collections::HashMap;
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;

use crate::http::Endpoint;

pub struct Slot {
    pub id: i64,
    pub busy: bool,
    pub task: Option<i64>,
    /// Tokens generated so far by the slot's current (or last) task.
    pub decoded: Option<u64>,
}

#[derive(Default)]
pub struct Snapshot {
    pub at: Option<Instant>,
    /// Why some or all of the numbers are missing.
    pub error: Option<String>,
    pub name: Option<String>,
    pub ctx: Option<u64>,
    pub slots: Vec<Slot>,
    pub metrics: HashMap<String, f64>,
    /// Server-wide settings worth showing, in display order.
    pub settings: Vec<(String, String)>,
    /// False when the server answered /metrics with "not enabled".
    pub metrics_enabled: bool,
}

impl Snapshot {
    /// Looks a metric up by the end of its name, so "llamacpp:x" and other
    /// servers' "prefix_x" both match "x".
    pub fn metric(&self, name: &str) -> Option<f64> {
        self.metrics
            .iter()
            .find(|(k, _)| k.ends_with(name) && k[..k.len() - name.len()].ends_with([':', '_']))
            .map(|(_, v)| *v)
    }
}

pub fn start(endpoint: Endpoint, key: Option<String>, interval: Duration) -> Receiver<Snapshot> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let mut props = None;
        for round in 0u64.. {
            let started = Instant::now();
            // /props barely changes, so it's only re-read every 30 rounds.
            if round % 30 == 0 {
                props = None;
            }
            let snap = poll(&endpoint, key.as_deref(), &mut props);
            if tx.send(snap).is_err() {
                break;
            }
            thread::sleep(interval.saturating_sub(started.elapsed()));
        }
    });
    rx
}

fn poll(ep: &Endpoint, key: Option<&str>, props: &mut Option<Value>) -> Snapshot {
    let mut snap = Snapshot { at: Some(Instant::now()), ..Default::default() };
    let mut unauthorized = false;
    let mut get = |path: &str| -> Option<String> {
        match ep.get(path, key) {
            Ok((200, body)) => Some(body),
            Ok((401 | 403, _)) => {
                unauthorized = true;
                None
            }
            _ => None,
        }
    };

    let health = match ep.get("/health", key) {
        Ok((_, body)) => serde_json::from_str::<Value>(&body).unwrap_or(Value::Null),
        Err(e) => {
            snap.error = Some(format!("no answer from {} ({e})", ep.url));
            return snap;
        }
    };
    if props.is_none() {
        *props = get("/props").and_then(|b| serde_json::from_str(&b).ok());
    }
    let slots = get("/slots").and_then(|b| serde_json::from_str::<Value>(&b).ok());
    let metrics = get("/metrics");
    let models = if props.is_none() { get("/v1/models").and_then(|b| serde_json::from_str(&b).ok()) } else { None };

    let props = props.as_ref().unwrap_or(&Value::Null);
    snap.name = model_name(props, &health, models.as_ref());
    snap.ctx = props
        .pointer("/default_generation_settings/n_ctx")
        .or_else(|| health.get("max_context"))
        .and_then(Value::as_u64);
    snap.slots = slots.as_ref().and_then(Value::as_array).map(|a| a.iter().map(parse_slot).collect()).unwrap_or_default();
    if snap.ctx.is_none() {
        snap.ctx = slots.as_ref().and_then(|s| s.pointer("/0/n_ctx")).and_then(Value::as_u64);
    }
    snap.metrics_enabled = metrics.is_some();
    snap.metrics = metrics.as_deref().map(parse_metrics).unwrap_or_default();
    // Strata answers /metrics with JSON unless asked for Prometheus text. Its
    // /slots has no token count, but the JSON's "live" part does.
    if let Some(json) = metrics.as_deref().filter(|m| m.trim_start().starts_with('{')).and_then(|m| serde_json::from_str::<Value>(m).ok()) {
        let (slots, metrics) = parse_json_metrics(&json);
        if !slots.is_empty() {
            snap.slots = slots;
        }
        snap.metrics.extend(metrics);
    }
    snap.settings = settings(props, &health);

    let status = health.get("status").and_then(Value::as_str).unwrap_or("");
    if unauthorized {
        snap.error = Some(match key {
            Some(_) => "the server rejected the API key".into(),
            None => "the server wants an API key: set LLMTOP_API_KEY".into(),
        });
    } else if !status.is_empty() && status != "ok" {
        snap.error = Some(status.to_string());
    } else if let Some(message) = health.pointer("/error/message").and_then(Value::as_str) {
        // llama.cpp answers 503 {"error": {"message": "Loading model"}} at startup.
        snap.error = Some(message.to_string());
    }
    snap
}

fn model_name(props: &Value, health: &Value, models: Option<&Value>) -> Option<String> {
    let s = |v: Option<&Value>| v.and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);
    let file = s(props.get("model_path")).map(|p| {
        let base = p.rsplit(['/', '\\']).next().unwrap_or(&p).to_string();
        base.strip_suffix(".gguf").map(str::to_string).unwrap_or(base)
    });
    s(props.get("model_alias"))
        .or(file)
        .or_else(|| s(health.get("model")))
        .or_else(|| s(models.and_then(|m| m.pointer("/data/0/id"))))
}

fn parse_slot(v: &Value) -> Slot {
    Slot {
        id: v.get("id").and_then(Value::as_i64).unwrap_or(0),
        // Newer builds say is_processing; older ones used state 1 for busy.
        busy: v
            .get("is_processing")
            .and_then(Value::as_bool)
            .unwrap_or_else(|| v.get("state").and_then(Value::as_i64) == Some(1)),
        task: v.get("id_task").and_then(Value::as_i64),
        decoded: v.pointer("/next_token/0/n_decoded").or_else(|| v.get("n_decoded")).and_then(Value::as_u64),
    }
}

/// Prometheus text format, keeping the last value of each metric name
/// (labels are dropped; llama.cpp doesn't use them).
fn parse_metrics(text: &str) -> HashMap<String, f64> {
    text.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| {
            let mut parts = l.split_whitespace();
            let name = parts.next()?;
            let value = parts.next()?.parse().ok()?;
            Some((name.split('{').next()?.to_string(), value))
        })
        .collect()
}

/// Strata's JSON /metrics. "live" is what the engine is doing now: one
/// request, or one entry per slot with --parallel. "totals" are its counters
/// since the start, mapped to llama.cpp's names so the rest reads them alike.
fn parse_json_metrics(v: &Value) -> (Vec<Slot>, HashMap<String, f64>) {
    let live = v.get("live").filter(|l| l.is_object());
    let totals = v.get("totals").cloned().unwrap_or(Value::Null);
    let num = |key: &str| totals.get(key).and_then(Value::as_f64);
    // Requests finished so far: the next request gets the next number, which
    // tells it apart from one that is still running.
    let task = totals.get("requests").and_then(Value::as_i64);
    let slot = |id: i64, s: &Value| Slot {
        id,
        busy: matches!(s.get("state").and_then(Value::as_str), Some("reading" | "generating" | "decoding")),
        task,
        decoded: Some(s.get("generated").and_then(Value::as_u64).unwrap_or(0)),
    };
    let slots = match live.and_then(|l| l.get("slots")).and_then(Value::as_array) {
        Some(list) if !list.is_empty() => {
            list.iter().map(|s| slot(s.get("slot").and_then(Value::as_i64).unwrap_or(0), s)).collect()
        }
        _ => live.map(|l| vec![slot(0, l)]).unwrap_or_default(),
    };
    let mut metrics = HashMap::new();
    let mut put = |name: &str, value: Option<f64>| {
        if let Some(n) = value {
            metrics.insert(format!("llamacpp:{name}"), n);
        }
    };
    put("tokens_predicted_total", num("output_tokens"));
    put("tokens_predicted_seconds_total", num("decode_ms").map(|ms| ms / 1000.0));
    // Prompt tokens the cache already held weren't read, as llama.cpp counts it.
    put("prompt_tokens_total", num("prompt_tokens").map(|n| n - num("reused").unwrap_or(0.0)));
    put("prompt_seconds_total", num("prompt_ms").map(|ms| ms / 1000.0));
    (slots, metrics)
}

fn settings(props: &Value, health: &Value) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut push = |k: &str, v: Option<&Value>| {
        if let Some(v) = v.and_then(scalar) {
            out.push((k.to_string(), v));
        }
    };
    push("slots", props.get("total_slots"));
    push("context", props.pointer("/default_generation_settings/n_ctx"));
    push("build", props.get("build_info"));
    push("vision", props.pointer("/modalities/vision"));
    let params = props.pointer("/default_generation_settings/params");
    for k in [
        "temperature", "top_k", "top_p", "min_p", "typical_p", "repeat_penalty", "repeat_last_n",
        "presence_penalty", "frequency_penalty", "dry_multiplier", "n_predict", "n_keep", "seed",
    ] {
        push(k, params.and_then(|p| p.get(k)));
    }
    // Servers that aren't llama.cpp often put their settings in /health.
    if let Some(h) = health.as_object() {
        for (k, v) in h {
            if !matches!(k.as_str(), "status" | "model") {
                push(k, Some(v));
            }
        }
    }
    out
}

fn scalar(v: &Value) -> Option<String> {
    match v {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(match (n.as_i64(), n.as_f64()) {
            (Some(i), _) => i.to_string(),
            (_, Some(f)) if f.fract() == 0.0 => format!("{f:.0}"),
            (_, Some(f)) => format!("{f:.3}").trim_end_matches('0').to_string(),
            _ => n.to_string(),
        }),
        Value::Bool(b) => Some(if *b { "yes" } else { "no" }.into()),
        _ => None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub const METRICS: &str = "# HELP llamacpp:prompt_tokens_total Number of prompt tokens processed.
# TYPE llamacpp:prompt_tokens_total counter
llamacpp:prompt_tokens_total 482113
llamacpp:tokens_predicted_total 120934
llamacpp:prompt_tokens_seconds 836.2
llamacpp:predicted_tokens_seconds 29.4
llamacpp:kv_cache_usage_ratio 0.23
llamacpp:requests_processing 1
llamacpp:requests_deferred 0
";

    pub const SLOTS: &str = r#"[
      {"id": 0, "id_task": 912, "n_ctx": 65536, "is_processing": true,
       "next_token": [{"has_next_token": true, "n_remain": -1, "n_decoded": 140}]},
      {"id": 1, "id_task": -1, "n_ctx": 65536, "is_processing": false,
       "next_token": [{"has_next_token": false, "n_remain": -1, "n_decoded": 0}]}
    ]"#;

    pub const PROPS: &str = r#"{
      "default_generation_settings": {"n_ctx": 65536,
        "params": {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "seed": 4294967295}},
      "total_slots": 4, "model_path": "/models/Qwen3-30B-A3B-Q4_K_M.gguf",
      "build_info": "b6000-abc123", "modalities": {"vision": false}
    }"#;

    pub fn snapshot() -> Snapshot {
        let props: Value = serde_json::from_str(PROPS).unwrap();
        let slots: Value = serde_json::from_str(SLOTS).unwrap();
        Snapshot {
            at: Some(Instant::now()),
            error: None,
            name: model_name(&props, &Value::Null, None),
            ctx: Some(65536),
            slots: slots.as_array().unwrap().iter().map(parse_slot).collect(),
            metrics: parse_metrics(METRICS),
            settings: settings(&props, &Value::Null),
            metrics_enabled: true,
        }
    }

    #[test]
    fn reads_llama_cpp() {
        let s = snapshot();
        assert_eq!(s.name.as_deref(), Some("Qwen3-30B-A3B-Q4_K_M"));
        assert_eq!(s.metric("predicted_tokens_seconds"), Some(29.4));
        assert_eq!(s.metric("tokens_predicted_total"), Some(120934.0));
        assert!(s.slots[0].busy && !s.slots[1].busy);
        assert_eq!(s.slots[0].decoded, Some(140));
        let keys: Vec<_> = s.settings.iter().map(|(k, v)| format!("{k}={v}")).collect();
        assert_eq!(
            keys,
            ["slots=4", "context=65536", "build=b6000-abc123", "vision=no", "temperature=0.7", "top_k=20",
             "top_p=0.8", "min_p=0", "seed=4294967295"]
        );
    }

    #[test]
    fn reads_strata_json_metrics() {
        let v: Value = serde_json::from_str(
            r#"{"engine": {"model": "inkling", "max_context": 131072},
                "live": {"state": "generating", "generated": 57, "tok_s": 31.2, "prompt_tokens": 900},
                "totals": {"requests": 4, "prompt_tokens": 5000, "reused": 2000, "output_tokens": 1200,
                           "prompt_ms": 2500.0, "decode_ms": 40000.0}}"#,
        )
        .unwrap();
        let (slots, metrics) = parse_json_metrics(&v);
        assert_eq!(slots.len(), 1);
        assert!(slots[0].busy);
        assert_eq!((slots[0].task, slots[0].decoded), (Some(4), Some(57)));
        let mut s = Snapshot::default();
        s.metrics = metrics;
        assert_eq!(s.metric("tokens_predicted_total"), Some(1200.0));
        assert_eq!(s.metric("tokens_predicted_seconds_total"), Some(40.0));
        assert_eq!(s.metric("prompt_tokens_total"), Some(3000.0));
        assert_eq!(s.metric("prompt_seconds_total"), Some(2.5));

        // --parallel: one entry per slot, "decoding" is its word for generating.
        let v: Value = serde_json::from_str(
            r#"{"live": {"state": "generating", "slots": [
                  {"slot": 0, "state": "decoding", "generated": 12},
                  {"slot": 1, "state": "idle", "held_tokens": 300}]},
                "totals": {"requests": 1}}"#,
        )
        .unwrap();
        let (slots, _) = parse_json_metrics(&v);
        assert_eq!(slots.iter().map(|s| (s.id, s.busy, s.decoded)).collect::<Vec<_>>(),
                   [(0, true, Some(12)), (1, false, Some(0))]);

        // Idle: the slot is still there, so the end of a request is seen.
        let v: Value = serde_json::from_str(r#"{"live": {"state": "idle", "generated": null}, "totals": {"requests": 5}}"#).unwrap();
        let (slots, _) = parse_json_metrics(&v);
        assert_eq!((slots[0].busy, slots[0].task, slots[0].decoded), (false, Some(5), Some(0)));
    }

    #[test]
    fn older_slots_use_state() {
        let v: Value = serde_json::from_str(r#"{"id": 2, "state": 1, "n_decoded": 7}"#).unwrap();
        let s = parse_slot(&v);
        assert!(s.busy);
        assert_eq!(s.decoded, Some(7));
    }

    #[test]
    fn suffix_lookup_needs_a_separator() {
        let mut s = Snapshot::default();
        s.metrics.insert("vllm:generation_tokens_total".into(), 5.0);
        assert_eq!(s.metric("tokens_total"), Some(5.0));
        assert_eq!(s.metric("n_tokens_total"), None);
    }
}
