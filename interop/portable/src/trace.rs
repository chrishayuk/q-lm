//! Run inputs and write what was observed: `index.jsonl` (sequence, step, stage, dtype, count) and `data.bin`.
use crate::{artifact::Artifact, run::*, tensor::*};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fs, io::{BufWriter, Write}, path::Path, rc::Rc};

#[derive(Deserialize)]
pub struct Inputs { pub end: usize, pub sequences: Vec<Seq> }
#[derive(Deserialize)]
pub struct Seq { pub kind: String, pub ids: Vec<usize> }
/// Reals are f64 bit patterns in hexadecimal, so nothing is lost in JSON.
#[derive(Clone, Serialize, Deserialize)]
pub struct Change { pub seq: usize, pub label: String, #[serde(default)] pub overrides: Vec<OverrideSpec>, #[serde(default)] pub patches: Vec<Patch> }
#[derive(Clone, Serialize, Deserialize)]
pub struct OverrideSpec { pub step: usize, pub stage: String, #[serde(default)] pub ints: Option<Vec<i64>>, #[serde(default)] pub reals: Option<Vec<String>> }
#[derive(Clone, Serialize, Deserialize)]
pub struct Patch { pub operand: String, pub axis: usize, pub index: usize, pub reals: Vec<String> }
pub fn hex(x: f64) -> String { format!("{:016x}", x.to_bits()) }
pub fn unhex(s: &str) -> f64 { f64::from_bits(u64::from_str_radix(s, 16).expect("a bit pattern")) }

pub struct Writer { ix: BufWriter<fs::File>, bin: BufWriter<fs::File> }
impl Writer {
    pub fn new(dir: &Path) -> std::io::Result<Self> { fs::create_dir_all(dir)?; Ok(Writer { ix: BufWriter::new(fs::File::create(dir.join("index.jsonl"))?), bin: BufWriter::new(fs::File::create(dir.join("data.bin"))?) }) }
    pub fn put(&mut self, s: usize, t: usize, stage: &str, v: &Tensor) -> std::io::Result<()> {
        let (d, n) = match &v.data { Data::F(x) => { for y in x { self.bin.write_all(&y.to_le_bytes())?; } ("f64", x.len()) } Data::I(x) => { for y in x { self.bin.write_all(&y.to_le_bytes())?; } ("i64", x.len()) } };
        writeln!(self.ix, "{{\"s\":{s},\"t\":{t},\"n\":\"{stage}\",\"d\":\"{d}\",\"c\":{n}}}")
    }
}

/// Every stage of every position. The prediction at position t follows inputs 0..t.
pub fn run(a: &Artifact, inp: &Inputs, out: &Path, low: &mut dyn Lower, reset: bool) -> R<()> {
    let mut w = Writer::new(out).map_err(|e| e.to_string())?; let mut mc = Machine::new(&a.manifest, a.operands.clone())?;
    for (s, q) in inp.sequences.iter().enumerate() {
        if reset || s == 0 { mc.reset()?; }
        for t in 0..q.ids.len() {
            if t == 0 { mc.enter("begin", None, low)?; } else { mc.enter("step", Some(q.ids[t - 1]), low)?; }
            for (stage, path) in &a.manifest.program.observe { if let Some(v) = mc.seen.get(path) { w.put(s, t, stage, v).map_err(|e| e.to_string())?; } }
        }
    }
    Ok(())
}

/// Each change applied to its whole sequence; the observed `logp` of every position's own target.
pub fn counterfactuals(a: &Artifact, inp: &Inputs, ch: &[Change], low: &mut dyn Lower) -> R<Vec<Vec<String>>> {
    let obs = &a.manifest.program.observe; let logp = obs.get("logp").ok_or("no stage logp")?;
    ch.iter().map(|c| {
        let mut ops: BTreeMap<String, Val> = a.operands.clone();
        for p in &c.patches {
            let t = Rc::make_mut(ops.get_mut(&p.operand).ok_or("patch: no such operand")?); let (r, k) = (t.shape[0], t.shape[1]);
            let Data::F(d) = &mut t.data else { return Err("patch: not real".into()) };
            for (i, x) in p.reals.iter().enumerate() { let at = if p.axis == 0 { p.index * k + i } else { i * k + p.index }; d[at] = unhex(x); }
            if p.reals.len() != if p.axis == 0 { k } else { r } { return Err("patch: wrong length".into()); }
        }
        let mut mc = Machine::new(&a.manifest, ops)?;
        mc.overrides = c.overrides.iter().map(|o| Ok(Override { step: o.step, path: obs.get(&o.stage).ok_or("override: no such stage")?.clone(),
            value: Rc::new(match (&o.ints, &o.reals) { (Some(i), None) => Tensor::i(vec![i.len()], i.clone()), (None, Some(f)) => Tensor::f(vec![f.len()], f.iter().map(|x| unhex(x)).collect()), _ => return Err("override: ints or reals".into()) }) })).collect::<R<_>>()?;
        let q = &inp.sequences[c.seq].ids; let mut o = Vec::new();
        for t in 0..q.len() {
            if t == 0 { mc.enter("begin", None, low)?; } else { mc.enter("step", Some(q[t - 1]), low)?; }
            o.push(hex(mc.seen[logp].fs()?[q[t]]));
        }
        if mc.fired != c.overrides.len() { return Err(format!("{}: {} of {} overrides applied", c.label, mc.fired, c.overrides.len())); }
        Ok(o)
    }).collect()
}
