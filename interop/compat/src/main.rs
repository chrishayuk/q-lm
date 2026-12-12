//! Gates B1 and B2: every file the public fixture writers produce, and every logit they execute to.
//! usage: compat-X WORK OUT.json  (WORK is emptied first: both builds must be given the same path)
use larql_models::inventory::build_inventory;
use larql_vindex::format::vindex3 as v3;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs, path::Path};
use v3::opplan::exec::{backend::PlanBackend, decode::DecodeSession, execute_plan, kv::RowKvState, operands::{OperandStore, RepresentationSource}, production::ProductionBackend, reference::ReferenceBackend};

type Facts = BTreeMap<String, String>;
fn sha(b: &[u8]) -> String { format!("{:x}", Sha256::digest(b)) }
fn files(root: &Path, at: &Path, out: &mut Facts, name: &str) {
    for e in fs::read_dir(at).unwrap() { let p = e.unwrap().path(); if p.is_dir() { files(root, &p, out, name); } else { out.insert(format!("{name}/file/{}", p.strip_prefix(root).unwrap().display()), sha(&fs::read(&p).unwrap())); } }
}
fn bits(v: &[f32]) -> String { let b: Vec<u8> = v.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(); format!("{} values {}", v.len(), sha(&b)) }

/// Stepped from empty, then from a state carried over after the third token, then in batch.
fn run<B: PlanBackend>(plan: &v3::opplan::ComponentOpPlan, store: &OperandStore, b: &B, tokens: &[u32]) -> Facts {
    let mut f = Facts::new();
    let stepped = || -> Result<Vec<f32>, String> {
        let mut s = DecodeSession::new(plan, store, b, Box::new(RowKvState::default())).map_err(|e| e.to_string())?; let mut all = vec![];
        for &t in tokens { all.extend(s.step(t).map_err(|e| e.to_string())?.logits.unwrap_or_default()); } Ok(all)
    };
    let resumed = || -> Result<Vec<f32>, String> {
        let mut kv = RowKvState::default(); let mut all = vec![];
        for part in [&tokens[..3], &tokens[3..]] { let mut s = DecodeSession::with_kv_state(plan, store, b, &mut kv).map_err(|e| e.to_string())?; for &t in part { all.extend(s.step(t).map_err(|e| e.to_string())?.logits.unwrap_or_default()); } } Ok(all)
    };
    let batch = || -> Result<Vec<f32>, String> { Ok(execute_plan(plan, store, tokens, b).map_err(|e| e.to_string())?.logits.unwrap_or_default()) };
    for (k, r) in [("stepped", stepped()), ("resumed", resumed()), ("batch", batch())] { f.insert(k.into(), r.map_or_else(|e| format!("refused: {e}"), |v| bits(&v))); }
    f
}

fn container(name: &str, dir: &Path, out: &mut Facts) {
    files(dir, dir, out, name);
    let mut note = |k: &str, v: String| { out.insert(format!("{name}/{k}"), v); };
    let inspection = match v3::inspect::inspect_container(dir, true) { Ok(i) => i, Err(e) => return note("inspect", format!("refused: {e}")) };
    note("inspect", sha(format!("{inspection:?}").as_bytes()));
    for c in inspection.graph.components.iter().map(|c| c.id.clone()) {
        let plan = match v3::opplan::plan_component_ops(&inspection, dir, &c) { Ok(o) if o.closed() && o.plan.is_some() => o.plan.unwrap(), Ok(o) => { note(&format!("{c}/plan"), format!("open: {:?}", o.defects)); continue } Err(e) => { note(&format!("{c}/plan"), format!("refused: {e}")); continue } };
        note(&format!("{c}/plan"), sha(serde_json::to_string(&plan).unwrap().as_bytes()));
        let store = match OperandStore::open_for(dir, &inspection, None, RepresentationSource::Stored) { Ok(s) => s, Err(e) => { note(&format!("{c}/store"), format!("refused: {e}")); continue } };
        let t = [3u32, 1, 4, 1, 5, 9, 2];
        for (k, v) in run(&plan, &store, &ReferenceBackend, &t) { note(&format!("{c}/reference/{k}"), v); }
        for (k, v) in run(&plan, &store, &ProductionBackend::new(), &t) { note(&format!("{c}/production/{k}"), v); }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect(); let work = Path::new(&a[1]); let _ = fs::remove_dir_all(work); let mut out = Facts::new();
    type Write = fn(&Path); // a checkpoint writer
    let models: Vec<(&str, Write)> = vec![
        ("dense", v3::fixtures::dense_f32_model), ("glimmer", v3::fixtures::miniature_glimmer), ("hybrid", v3::fixtures::hybrid_lllf_f32_model), ("gemma3", v3::fixtures::gemma3_text_checkpoint),
        ("gated-q", v3::fixtures::gated_q_f32_model), ("gpt2", |d| drop(v3::fixtures_gpt2::miniature_gpt2(d))), ("gpt-neo", |d| drop(v3::fixtures_gpt_neo::miniature_gpt_neo(d))), ("hyper-connection", v3::fixtures_hyper_connection::hyper_connected_llama),
        ("qwen2-moe", v3::fixtures_qwen::miniature_qwen2_moe), ("gpt-oss", |d| v3::fixtures_routed::miniature_gpt_oss(d, false)), ("routed", v3::fixtures_routed::miniature_routed), ("kimi-kda-mla", v3::fixtures_kimi::hybrid_kda_mla_f32_model), ("kimi-moe", v3::fixtures_kimi::kimi_per_expert_moe_f32_model), ("fp8", v3::fixtures::dense_fp8_model)];
    for (name, write) in models {
        let (ckpt, dir) = (work.join(name).join("checkpoint"), work.join(name).join("container")); fs::create_dir_all(&ckpt).unwrap(); fs::create_dir_all(&dir).unwrap();
        let got = std::panic::catch_unwind(|| { write(&ckpt); build_inventory(&ckpt).map_err(|e| e.to_string()).and_then(|i| v3::encode::encode_system(&[("target".into(), i)], &dir).map_err(|e| e.to_string())) });
        match got { Ok(Ok(_)) => container(name, &dir, &mut out), Ok(Err(e)) => { out.insert(format!("{name}/encode"), format!("refused: {e}")); } Err(_) => { out.insert(format!("{name}/encode"), "panicked".into()); } }
    }
    type Make = fn(&Path) -> std::path::PathBuf;
    let made: Vec<(&str, Make)> = vec![("bf16-with-q8", v3::fixtures::bf16_container_with_q8_pack), ("gemma3-container", v3::fixtures::gemma3_text_container)];
    for (name, make) in made { let d = work.join(name); fs::create_dir_all(&d).unwrap(); container(name, &make(&d), &mut out); }
    println!("{} facts, {} refused, {} files", out.len(), out.values().filter(|v| v.starts_with("refused") || *v == "panicked").count(), out.keys().filter(|k| k.contains("/file/")).count());
    fs::write(&a[2], serde_json::to_string_pretty(&out).unwrap()).unwrap();
}
