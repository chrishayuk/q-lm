//! composed_reference CHECKPOINT INPUTS OUT [CONTROL]: native `ComposedSession::next_log_probs` of a composition cut at its
//! exact stage (QLM-VINDEX-003 stage E). The stage's settings are the checkpoint's own (`mixture.exact`, `composition.exact_prefix`).
//! Array read path (the engine's parity reference); `graph` as a fourth argument runs the graph read path instead, for the report.
use qlm_block::{route::Policy, ComposeConfig, ComposeData, Composition, Model, ReadPath, Sections};
use qlm_portable_experiment::{tensor::Tensor, trace::*};
use std::{path::Path, sync::Arc};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ck = qlm_format::Checkpoint::open(&a[1]).expect("checkpoint");
    let m = Arc::new(Model::from_checkpoint_base_only(&ck).expect("base model"));
    let exact = Arc::new(Sections::from_checkpoint(&ck).expect("sections").exact.expect("an exact memory"));
    let man: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(Path::new(&a[1]).join("manifest.json")).unwrap()).unwrap();
    let (mix, comp) = (&man["config"]["mixture"]["exact"], &man["config"]["composition"]);
    assert_eq!(mix["kind"], "log_linear");
    let words = std::fs::read_to_string(Path::new(&a[1]).join("vocab.txt")).unwrap();
    let unk = words.lines().position(|w| w == "<unk>").expect("<unk>");
    let inp: Inputs = serde_json::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap();
    let config = serde_json::json!({"version": 1, "end": inp.end, "unk": unk, "spell": null, "stages": [
        {"kind": "exact_log_linear", "k_base": mix["k_base"], "w": mix["w"], "floor": mix["floor"], "prefix": comp["exact_prefix"]}]});
    let config = ComposeConfig::from_json(&config).expect("configuration");
    let data = ComposeData { exact: Some(exact), evidence_mask: None, slots: None, char_ngram: None, words: None, numeric: None };
    let c = Composition::new(config, data, m.v1()).expect("composition");
    let graph = a.get(4).is_some_and(|x| x == "graph");
    let mut w = Writer::new(Path::new(&a[3])).unwrap();
    for (s, q) in inp.sequences.iter().enumerate() {
        let n = q.ids.len().max(1);
        let path = if graph { ReadPath::Graph { max_tokens: n } } else { ReadPath::Array };
        let mut st = c.session_on_path(m.clone(), Policy::Threshold, n, None, path).expect("session");
        for (t, &tok) in q.ids.iter().enumerate() {
            let lp = st.next_log_probs().expect("log-probabilities");
            w.put(s, t, "logp", &Tensor::f(vec![lp.len()], lp)).unwrap();
            st.push_unscored(tok as u32).expect("push");
        }
    }
    println!("native composition cut at exact_log_linear, {} path: {} streams, k_base {} w {} floor {} prefix {}", if graph { "graph" } else { "array" }, inp.sequences.len(), mix["k_base"], mix["w"], mix["floor"], comp["exact_prefix"]);
}
