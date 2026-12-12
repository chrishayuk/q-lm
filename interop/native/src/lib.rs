//! Definitions of a declared program, run on public qlm-block kernels. A kernel is chosen by the content id of the
//! definition's body (`lowerings.json`), so an edited body has no kernel. Nothing here runs a whole model.
use qlm_block::{memory::Memory, readout::{logsumexp, Readout}, role::{Role, RoleKind}, read, route::Slot, Addressing, AttentionConfig, Embeddings, Hmm, Relevance, Selection, Weighting};
use qlm_portable_experiment::{run::Lower, tensor::{Tensor, Val, R}};
use std::{collections::{BTreeMap, HashMap}, rc::Rc};

enum Kernel { Address(Addressing, Relevance), Route(AttentionConfig), Read(Embeddings), Filter(Hmm), Project(Role), Memory(Memory), Readout(Readout), LogSoftmax, Sorted }

pub struct Native { table: BTreeMap<String, String>, cache: HashMap<(String, Vec<usize>), (Kernel, Vec<Val>)>, pub calls: BTreeMap<String, usize>, pub missed: BTreeMap<String, usize>, pub strict: bool }

impl Native {
    pub fn new(strict: bool) -> Self { Native { table: serde_json::from_str(include_str!("../lowerings.json")).expect("a table of ids"), cache: HashMap::new(), calls: BTreeMap::new(), missed: BTreeMap::new(), strict } }
}
fn v(a: &Val) -> R<Vec<f64>> { Ok(a.fs()?.to_vec()) }
fn ids(a: &Val) -> R<Vec<usize>> { Ok(a.is()?.iter().map(|&i| i as usize).collect()) }
fn real(d: Vec<f64>) -> Val { Rc::new(Tensor::f(vec![d.len()], d)) }
fn ints(d: impl Iterator<Item = usize>) -> Val { let d: Vec<i64> = d.map(|i| i as i64).collect(); Rc::new(Tensor::i(vec![d.len()], d)) }

/// Build a kernel from a definition's operand arguments. `at` says which arguments are operands.
fn build(kind: &str, a: &[Val]) -> R<(Kernel, &'static [usize])> {
    Ok(match kind {
        "address" | "address_by_query" => {
            let q1 = a[2].shape[1]; let b = v(&a[4])?;
            let rel = Relevance { m: v(&a[3])?, bb: b.try_into().map_err(|_| "four bands")?, qb: if a.len() > 5 { Some(v(&a[5])?) } else { None } };
            (Kernel::Address(Addressing { q1, eq1: v(&a[2])?, bands: [1, 3, 7] }, rel), if a.len() > 5 { &[2, 3, 4, 5] } else { &[2, 3, 4] })
        }
        "route_softmax" => (Kernel::Route(AttentionConfig { candidates: Default::default(), selection: Selection::All, weighting: Weighting::Softmax { temp: 1.0 } }), &[]),
        "route_positive_top4_damped" => (Kernel::Route(AttentionConfig::legacy(4)), &[]),
        "weighted_read" => (Kernel::Read(Embeddings::dense(a[0].shape[1], v(&a[0])?)), &[0]),
        "hmm_filter" => (Kernel::Filter(Hmm::new(a[3].shape[0], a[3].shape[1], vec![0.0; a[3].shape[0]], v(&a[2])?, v(&a[3])?)), &[2, 3]),
        "project" => (Kernel::Project(Role { kind: RoleKind::Occurrence, hmm: None, dim: a[1].shape[1], p: v(&a[1])?, mu: v(&a[2])?, scl: a[3].fs()?[0], table: None }), &[1, 2, 3]),
        "nearest_memory4" => (Kernel::Memory(Memory::new(a[1].shape[1], a[2].shape[1], v(&a[1])?, v(&a[2])?, a[3].fs()?[0], 4).v2()), &[1, 2, 3]),
        "readout" => (Kernel::Readout(Readout { din: a[1].shape[0] - 1, v1: a[1].shape[1], w: v(&a[1])? }), &[1]),
        "log_softmax" => (Kernel::LogSoftmax, &[]),
        // the definition holds for any keys; this kernel only for sorted ones, so it looks before it accepts
        "find_in_sorted_keys" => { if a[0].is()?.windows(2).any(|w| w[0] > w[1]) { return Err("the keys are not sorted: this kernel does not apply".into()); } (Kernel::Sorted, &[0]) }
        k => return Err(format!("no kernel named {k}")),
    })
}

fn apply(k: &Kernel, a: &[Val]) -> R<Vec<Val>> {
    Ok(match k {
        Kernel::Address(ad, rel) => { let cur = a[0].scalar_i()? as usize; let mut seq = ids(&a[1])?; let t = seq.len() + 1; seq.push(cur); vec![real(ad.scores(cur, &seq, t, rel))] }
        Kernel::Route(c) => { let r = c.weigh(a[0].fs()?); vec![ints(r.iter().map(|s| s.0)), real(r.iter().map(|s| s.1).collect())] }
        Kernel::Read(e) => { let route: Vec<Slot> = ids(&a[2])?.into_iter().zip(a[3].fs()?).map(|(node, &weight)| Slot { node, weight }).collect(); vec![real(read::read(e, &ids(&a[1])?, &route))] }
        Kernel::Filter(h) => { let (mut pred, mut post) = (v(&a[0])?, vec![0.0; h.k]); h.filter_step(&mut pred, &mut post, a[1].scalar_i()? as usize); vec![real(post), real(pred)] }
        Kernel::Project(r) => vec![real(r.project(a[0].fs()?))],
        Kernel::Memory(m) => { let x = m.activate(a[0].fs()?); let f = m.output(&x); vec![ints(x.keys.into_iter()), real(x.weights), real(f)] }
        Kernel::Readout(r) => vec![real(r.logits(a[0].fs()?, 1))],
        Kernel::Sorted => { let (c, k) = (a[0].is()?, a[1].scalar_i()?); let i = c.partition_point(|&x| x < k); vec![ints(i..i + c[i..].partition_point(|&x| x == k))] }
        Kernel::LogSoftmax => { let z = a[0].fs()?; let s = logsumexp(z); vec![real(z.iter().map(|x| x - s).collect())] }
    })
}

impl Lower for Native {
    fn call(&mut self, id: &str, a: &[Val]) -> Option<R<Vec<Val>>> {
        let Some(kind) = self.table.get(id).cloned() else {
            *self.missed.entry(id.into()).or_default() += 1;
            return if self.strict { Some(Err(format!("definition {id} has no qualified kernel"))) } else { None };
        };
        if kind == "interpret" { return None; } // composition only: its parts are lowered
        *self.calls.entry(kind.clone()).or_default() += 1;
        let (fixed, key);
        if let Some(f) = operand_args(&kind, a.len()) { fixed = f; key = (id.to_string(), f.iter().map(|&i| Rc::as_ptr(&a[i]) as usize).collect::<Vec<_>>()); } else { return Some(Err(format!("no kernel named {kind}"))); }
        if !self.cache.contains_key(&key) {
            match build(&kind, a) { Ok((k, at)) => { debug_assert_eq!(at, fixed); self.cache.insert(key.clone(), (k, at.iter().map(|&i| a[i].clone()).collect())); } Err(e) => return Some(Err(e)) }
        }
        Some(apply(&self.cache[&key].0, a))
    }
}
fn operand_args(k: &str, n: usize) -> Option<&'static [usize]> {
    Some(match k { "address" => &[2, 3, 4], "address_by_query" if n == 6 => &[2, 3, 4, 5], "route_softmax" | "route_positive_top4_damped" | "log_softmax" => &[], "weighted_read" | "find_in_sorted_keys" => &[0], "hmm_filter" => &[2, 3], "project" | "nearest_memory4" => &[1, 2, 3], "readout" => &[1], _ => return None })
}
