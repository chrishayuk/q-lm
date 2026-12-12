//! Open an artifact folder: parse, admit, then verify and decode every payload. Any doubt is a refusal.
use crate::check::{check, Report};
use crate::ir::*;
use crate::tensor::{size, Tensor, Val};
use std::{collections::BTreeMap, fs, path::Path, rc::Rc};

pub struct Artifact { pub manifest: Manifest, pub operands: BTreeMap<String, Val>, pub words: Vec<String>, pub report: Report }

fn payload(dir: &Path, id: &str) -> Result<Vec<u8>, String> {
    if id.len() != 64 || !id.bytes().all(|b| b.is_ascii_hexdigit()) { return Err(format!("{id:?} is not a payload id")); }
    let b = fs::read(dir.join("payloads").join(id)).map_err(|e| format!("payload {id}: {e}"))?;
    if sha(&b) != id { return Err(format!("payload {id} does not match its SHA-256")); }
    Ok(b)
}

pub fn parse(text: &str) -> Result<Manifest, String> { serde_json::from_str(text).map_err(|e| format!("manifest: {e}")) }

pub fn open(dir: &Path) -> Result<Artifact, String> {
    let manifest = parse(&fs::read_to_string(dir.join("manifest.json")).map_err(|e| format!("manifest: {e}"))?)?;
    let report = check(&manifest)?;
    let v = &manifest.vocabulary; let text = String::from_utf8(payload(dir, &v.payload)?).map_err(|_| "the vocabulary is not UTF-8")?;
    let words: Vec<String> = text.strip_suffix('\n').unwrap_or(&text).split('\n').map(String::from).collect();
    if words.len() != v.size { return Err(format!("{} words, not {}", words.len(), v.size)); }
    let mut operands = BTreeMap::new();
    for (n, o) in &manifest.operands {
        let b = payload(dir, &o.payload)?; let want = size(&o.shape) * if o.dtype == DType::F32 { 4 } else { 8 };
        if b.len() != want { return Err(format!("operand {n}: {} bytes, not {want}", b.len())); }
        let w = b.chunks_exact(8).map(|c| <[u8; 8]>::try_from(c).expect("8 bytes"));
        operands.insert(n.clone(), Rc::new(match o.dtype {
            DType::F64 => Tensor::f(o.shape.clone(), w.map(f64::from_le_bytes).collect()),
            DType::I64 => Tensor::i(o.shape.clone(), w.map(i64::from_le_bytes).collect()),
            DType::F32 => return Err(format!("operand {n}: this interpreter does not decode F32")),
        }));
    }
    Ok(Artifact { manifest, operands, words, report })
}
