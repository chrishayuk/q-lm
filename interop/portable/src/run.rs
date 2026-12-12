//! The reference interpreter: f64, one statement at a time, no knowledge of any model.
use crate::ir::*;
use crate::tensor::{self as t, Data, Tensor, Val, R};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

/// Replace a named value when it is computed at one step (a counterfactual).
#[derive(Clone, Debug)]
pub struct Override { pub step: usize, pub path: String, pub value: Val }

/// An executor may run a definition on a kernel of its own. It is asked by the definition's content id, so a changed
/// body is never mistaken for the one the kernel was qualified against. `None`: not lowered; interpret the body.
pub trait Lower { fn call(&mut self, id: &str, args: &[Val]) -> Option<R<Vec<Val>>>; }
pub struct Interpret;
impl Lower for Interpret { fn call(&mut self, _: &str, _: &[Val]) -> Option<R<Vec<Val>>> { None } }

pub struct Machine<'a> {
    pub m: &'a Manifest, pub operands: BTreeMap<String, Val>, ids: HashMap<String, String>,
    regions: BTreeMap<String, Val>, pub step: usize, pub overrides: Vec<Override>, pub fired: usize,
    /// Values bound in the last step, by path (kept only for observed paths).
    pub seen: BTreeMap<String, Val>, watch: Vec<String>,
}
type Scope = HashMap<String, Val>;

impl<'a> Machine<'a> {
    pub fn new(m: &'a Manifest, operands: BTreeMap<String, Val>) -> R<Self> {
        let n = &m.numerics;
        for (what, d) in [("storage", n.storage), ("decode", n.decode), ("compute", n.compute), ("accumulate", n.accumulate), ("state", n.state), ("output", n.output)] {
            if d != DType::F64 { return Err(format!("this interpreter computes in F64; the contract declares {what} {d:?}")); }
        }
        let ids = m.program.definitions.iter().map(|(k, d)| (k.clone(), d.id())).collect();
        let mut s = Machine { m, operands, ids, regions: BTreeMap::new(), step: 0, overrides: vec![], fired: 0, seen: BTreeMap::new(), watch: m.program.observe.values().cloned().collect() };
        s.reset()?; Ok(s)
    }
    pub fn reset(&mut self) -> R<()> {
        self.step = 0; let m = self.m;
        for k in m.program.regions.keys() { let v = self.initial(k)?; self.regions.insert(k.clone(), v); }
        Ok(())
    }
    fn initial(&self, k: &str) -> R<Val> {
            let r = &self.m.program.regions[k];
            Ok(match (&r.init, r.dtype) {
                (Init::Operand(o), _) => self.operands[o].clone(),
                (Init::Zeros, DType::F64) => Rc::new(Tensor::f(r.shape.clone(), vec![0.0; t::size(&r.shape)])),
                (Init::Empty, d) => { let mut sh = vec![0]; sh.extend(&r.shape); Rc::new(Tensor { shape: sh, data: if d == DType::I64 { Data::I(vec![]) } else { Data::F(vec![]) } }) }
                _ => return Err(format!("region {k}: cannot be initialised")),
            })
    }
    /// The next prediction: `begin` before any input, the entry that names this input if there is one, else `step`.
    pub fn feed(&mut self, input: Option<usize>, low: &mut dyn Lower) -> R<Vec<Val>> {
        let m = self.m; let e = match input { None => "begin", Some(x) => m.program.entries.iter().find(|(_, e)| e.input.as_ref().and_then(|i| i.only) == Some(x)).map_or("step", |(k, _)| k) };
        self.enter(e, input, low)
    }
    /// The whole continuation, for saving and restoring.
    pub fn state(&self) -> BTreeMap<String, Val> { self.regions.clone() }
    pub fn restore(&mut self, s: BTreeMap<String, Val>, step: usize) { self.regions = s; self.step = step; }

    /// Run an entry. `begin` has no input.
    pub fn enter(&mut self, entry: &str, input: Option<usize>, low: &mut dyn Lower) -> R<Vec<Val>> {
        let m = self.m; let e = m.program.entries.get(entry).ok_or_else(|| format!("no entry {entry}"))?;
        self.seen.clear(); let mut s = Scope::new();
        match (&e.input, input) {
            (Some(i), Some(x)) if x < i.below && i.only.is_none_or(|o| o == x) => { s.insert(i.name.clone(), Rc::new(Tensor::i(vec![], vec![x as i64]))); }
            (Some(i), Some(x)) => return Err(format!("input {} = {x} is not accepted (below {}, only {:?})", i.name, i.below, i.only)),
            (None, None) => {}
            _ => return Err(format!("{entry}: input given and expected do not agree")),
        }
        // a step that fails leaves the state as it was
        let before = self.regions.clone();
        if let Err(x) = self.block(&e.body, &mut s, "", low) { self.regions = before; return Err(x); }
        self.step += 1;
        Ok(e.returns.iter().map(|r| s[r].clone()).collect())
    }
    fn block(&mut self, body: &[Stmt], s: &mut Scope, path: &str, low: &mut dyn Lower) -> R<()> {
        for st in body {
            let a: Vec<Val> = st.args.iter().map(|n| match n.strip_prefix('@') { Some(o) => self.operands[o].clone(), None => s[n].clone() }).collect();
            let out: Vec<Val> = match &st.op {
                Op::Call { def, label } => {
                    let l = label.as_deref().unwrap_or(def); let inner_path = format!("{path}{l}/");
                    // a value observed or overridden inside the body needs the body
                    let inside = self.watch.iter().any(|w| w.starts_with(&inner_path)) || self.overrides.iter().any(|o| o.step == self.step && o.path.starts_with(&inner_path));
                    let lowered = if inside { None } else { low.call(&self.ids[def], &a) };
                    match lowered {
                        Some(r) => r.map_err(|e| format!("{inner_path} (lowered): {e}"))?,
                        None => { let d = &self.m.program.definitions[def]; let mut v: Scope = d.params.iter().cloned().zip(a).collect(); self.block(&d.body, &mut v, &inner_path, low)?; d.returns.iter().map(|r| v[r].clone()).collect() }
                    }
                }
                Op::Read { region } => vec![self.regions[region].clone()],
                Op::Write { region } => { self.regions.insert(region.clone(), a[0].clone()); vec![] }
                Op::Clear { region } => { let v = self.initial(region)?; self.regions.insert(region.clone(), v); vec![] }
                Op::Append { region } => {
                    let limit = self.m.program.regions[region].limit; let r = Rc::make_mut(self.regions.get_mut(region).expect("admitted"));
                    if limit.is_some_and(|l| r.shape[0] >= l) { return Err(format!("region {region} holds its limit of {} rows", r.shape[0])); }
                    r.shape[0] += 1;
                    match (&mut r.data, &a[0].data) { (Data::F(x), Data::F(y)) => x.extend(y), (Data::I(x), Data::I(y)) => x.extend(y), _ => return Err("append: another dtype".into()) } vec![]
                }
                op => vec![Rc::new(eval(op, &a).map_err(|e| format!("{path}{}: {e}", st.out.join(",")))?)],
            };
            for (n, mut v) in st.out.iter().zip(out) {
                let p = format!("{path}{n}");
                if let Some(o) = self.overrides.iter().find(|o| o.step == self.step && o.path == p) {
                    if std::mem::discriminant(&o.value.data) != std::mem::discriminant(&v.data) || o.value.shape.len() != v.shape.len() { return Err(format!("override of {p}: another type")); }
                    v = o.value.clone(); self.fired += 1;
                }
                if self.watch.contains(&p) { self.seen.insert(p, v.clone()); }
                s.insert(n.clone(), v);
            }
        }
        Ok(())
    }
}

fn eval(op: &Op, a: &[Val]) -> R<Tensor> {
    Ok(match op {
        Op::Const { dtype: DType::I64, value } => Tensor::i(vec![], vec![value.parse().map_err(|_| "bad integer")?]),
        Op::Const { value, .. } => Tensor::f(vec![], vec![value.parse().map_err(|_| "bad number")?]),
        Op::Take { axis } => t::take(&a[0], &a[1], *axis)?,
        Op::Slice { axis, from, to } => t::slice(&a[0], *axis, *from, *to)?,
        Op::Reshape { shape } => Tensor { shape: shape.clone(), data: a[0].data.clone() },
        Op::Contract { spec } => t::contract(&a[0], &a[1], spec)?,
        Op::Add {} | Op::Sub {} | Op::Mul {} | Op::Div {} | Op::Max {} | Op::Min {} => t::arith(&a[0], &a[1], op)?,
        Op::Map { func } => t::map(&a[0], *func)?,
        Op::Reduce { func, keep } => t::reduce(&a[0], *func, *keep)?,
        Op::Bucket { edges } => Tensor::i(a[0].shape.clone(), a[0].is()?.iter().map(|x| edges.iter().filter(|e| x > e).count() as i64).collect()),
        Op::Select { count, keep, ties } => t::select(&a[0], *count, *keep, *ties)?,
        Op::Concat {} => t::concat(a)?,
        Op::Group { func, size } => t::group(&a[0], &a[1], *func, *size)?,
        Op::Length {} => Tensor::i(vec![], vec![a[0].shape[0] as i64]),
        Op::Range {} => { let n = a[0].scalar_i()?; Tensor::i(vec![n.max(0) as usize], (0..n).collect()) }
        Op::Cast { to } => match (&a[0].data, to) { (Data::I(v), DType::F64) => Tensor::f(a[0].shape.clone(), v.iter().map(|&x| x as f64).collect()), (Data::F(_), DType::F64) => (*a[0]).clone(), _ => return Err("this interpreter has no such conversion".into()) },
        Op::Read { .. } | Op::Write { .. } | Op::Append { .. } | Op::Clear { .. } | Op::Call { .. } => unreachable!("handled by the block"),
    })
}
