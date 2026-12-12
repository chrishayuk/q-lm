//! Static admission: every name, shape and dtype of the program is derived before anything runs, every operand is
//! accounted for, and anything not understood is refused. Nothing is executed and no payload is read here, so a
//! program can be admitted without weights.
use crate::ir::*;
use crate::tensor::spec;
use std::collections::{BTreeMap, BTreeSet};

/// An extent: known, or named by what decides it at run time (a region's length, a selection's size).
#[derive(Clone, Debug, PartialEq)]
pub enum Dim { N(usize), Sym(String) }
#[derive(Clone, Debug, PartialEq)]
pub struct Type { pub dtype: DType, pub shape: Vec<Dim>, /// for a scalar count: the extent it counts
    pub counts: Option<Dim> }
type R<T> = Result<T, String>;
type Scope = BTreeMap<String, Type>;

fn ty(dtype: DType, shape: Vec<Dim>) -> Type { Type { dtype, shape, counts: None } }
fn fixed(dtype: DType, s: &[usize]) -> Type { ty(dtype, s.iter().map(|&n| Dim::N(n)).collect()) }
fn known(d: &Dim) -> R<usize> { match d { Dim::N(n) => Ok(*n), Dim::Sym(s) => Err(format!("an extent known only at run time ({s})")) } }

#[derive(Default, Debug)]
pub struct Report {
    pub used: BTreeSet<String>,
    /// (operation, count) over the program, each definition counted once per call.
    pub ops: BTreeMap<String, usize>,
    /// path -> type of every named value.
    pub values: BTreeMap<String, Type>,
    pub read: BTreeSet<String>, pub written: BTreeSet<String>,
}

struct Ck<'a> { m: &'a Manifest, rep: Report, fresh: usize }

pub fn check(m: &Manifest) -> R<Report> {
    if m.format != FORMAT { return Err(format!("format {:?} is not {FORMAT}", m.format)); }
    if m.notice != NOTICE { return Err("the notice that this is not a VINDEX3 container is missing or changed".into()); }
    if let Some(id) = &m.id { if *id != m.compute_id() { return Err("the manifest does not match its id".into()); } } else { return Err("the manifest has no id".into()); }
    if m.numerics.tolerance.parse::<f64>().map_or(true, |t| !(t.is_finite() && t >= 0.0)) { return Err("numerics.tolerance is not a number".into()); }
    if m.numerics.order != "ascending" { return Err(format!("numerics.order {:?} is not defined", m.numerics.order)); }
    let p = &m.program;
    if !p.entries.contains_key("step") { return Err("no step entry".into()); }
    let mut only = BTreeSet::new();
    for (k, e) in &p.entries {
        let special = !["begin", "step"].contains(&k.as_str());
        match e.input.as_ref().map(|i| (i.only, i.below)) {
            Some((Some(x), b)) if special => if x >= b || !only.insert(x) { return Err(format!("entry {k}: input {x} is out of range or has two entries")); },
            Some((None, _)) | None if !special => {}
            _ => return Err(format!("entry {k:?} is not defined: an entry other than begin and step names the one input it accepts")),
        }
    }
    if p.entries.get("begin").is_some_and(|e| e.input.is_some()) { return Err("begin takes no input".into()); }
    let mut c = Ck { m, rep: Report::default(), fresh: 0 };
    for (n, r) in &p.regions {
        if r.reset != "sequence" { return Err(format!("region {n}: reset {:?} is not defined", r.reset)); }
        if r.limit.is_some_and(|l| l == 0 || r.growth == Growth::Fixed) { return Err(format!("region {n}: a limit needs a positive number and a region that grows")); }
        match (&r.growth, &r.init) {
            (Growth::Append, Init::Empty) | (Growth::Fixed, Init::Zeros) => {}
            (Growth::Fixed, Init::Operand(o)) => {
                let d = m.operands.get(o).ok_or_else(|| format!("region {n}: operand {o} is not declared"))?;
                if d.shape != r.shape || d.dtype != r.dtype { return Err(format!("region {n}: its initial value {o} has another type")); }
                c.rep.used.insert(o.clone());
            }
            _ => return Err(format!("region {n}: this initial value does not fit its growth")),
        }
    }
    let mut outs = Vec::new();
    for (name, e) in &p.entries {
        let mut s = Scope::new();
        if let Some(i) = &e.input { s.insert(i.name.clone(), ty(DType::I64, vec![])); }
        c.block(&e.body, &mut s, &format!("{name}:"), true)?;
        outs.push(e.returns.iter().map(|r| s.get(r).cloned().ok_or_else(|| format!("{name} returns {r}, which is not defined"))).collect::<R<Vec<_>>>()?);
    }
    if outs.windows(2).any(|w| w[0] != w[1]) { return Err("the entries return different types".into()); }
    for (stage, path) in &p.observe {
        if !c.rep.values.contains_key(&format!("step:{path}")) { return Err(format!("observe {stage}: no value at {path}")); }
    }
    for (n, r) in &p.regions {
        if !c.rep.read.contains(n) || !c.rep.written.contains(n) { return Err(format!("region {n} is never {}", if c.rep.read.contains(n) { "written" } else { "read" })); }
        let _ = r;
    }
    let used_defs: BTreeSet<&str> = c.rep.ops.keys().filter_map(|k| k.strip_prefix("call ")).collect();
    if let Some(d) = p.definitions.keys().find(|d| !used_defs.contains(d.as_str())) { return Err(format!("definition {d} is never called")); }
    for (n, o) in &m.operands {
        match (c.rep.used.contains(n), m.carried.contains_key(n)) {
            (true, true) => return Err(format!("operand {n} is listed as carried, but the program reads it")),
            (false, false) => return Err(format!("operand {n} is neither read by the program nor listed as carried")),
            _ => {}
        }
        if c.rep.used.contains(n) && o.dtype != DType::I64 && o.dtype != m.numerics.storage { return Err(format!("operand {n} is stored as {:?}; the contract says {:?}", o.dtype, m.numerics.storage)); }
    }
    if let Some(n) = m.carried.keys().find(|n| !m.operands.contains_key(*n)) { return Err(format!("carried operand {n} is not declared")); }
    Ok(c.rep)
}

impl Ck<'_> {
    fn get(&mut self, s: &Scope, n: &str, entry: bool) -> R<Type> {
        if let Some(o) = n.strip_prefix('@') {
            if !entry { return Err(format!("a definition names operand {o}; it must be a parameter")); }
            let d = self.m.operands.get(o).ok_or_else(|| format!("operand {o} is not declared"))?;
            self.rep.used.insert(o.into()); return Ok(fixed(d.dtype, &d.shape));
        }
        s.get(n).cloned().ok_or_else(|| format!("{n} is not defined"))
    }
    fn block(&mut self, body: &[Stmt], s: &mut Scope, path: &str, entry: bool) -> R<()> {
        let mut labels = BTreeSet::new();
        for (i, st) in body.iter().enumerate() {
            let at = |e: String| format!("{path} statement {i} ({}): {e}", st.op.name());
            let a = st.args.iter().map(|n| self.get(s, n, entry)).collect::<R<Vec<_>>>().map_err(at)?;
            let outs = if let Op::Call { def, label } = &st.op {
                let d = self.m.program.definitions.get(def).ok_or_else(|| at(format!("definition {def} is not declared")))?.clone();
                let l = label.as_deref().unwrap_or(def);
                if !labels.insert(l.to_string()) { return Err(at(format!("two calls are labelled {l}"))); }
                if d.params.len() != a.len() { return Err(at(format!("{def} takes {} inputs", d.params.len()))); }
                if path.matches('/').count() > 16 { return Err(at("definitions nest too deeply (a cycle?)".into())); }
                *self.rep.ops.entry(format!("call {def}")).or_default() += 1;
                let mut inner: Scope = d.params.iter().cloned().zip(a).collect();
                self.block(&d.body, &mut inner, &format!("{path}{l}/"), false)?;
                d.returns.iter().map(|r| inner.get(r).cloned().ok_or_else(|| at(format!("{def} returns {r}, which is not defined")))).collect::<R<Vec<_>>>()?
            } else {
                *self.rep.ops.entry(st.op.name()).or_default() += 1;
                self.op(&st.op, &a, entry).map_err(at)?.into_iter().collect()
            };
            if outs.len() != st.out.len() { return Err(at(format!("{} results bound to {} names", outs.len(), st.out.len()))); }
            for (n, t) in st.out.iter().zip(outs) {
                if n.is_empty() || n.contains(['@', '/', ':']) { return Err(at(format!("{n:?} is not a name"))); }
                self.rep.values.insert(format!("{path}{n}"), t.clone());
                if s.insert(n.clone(), t).is_some() { return Err(at(format!("{n} is defined twice"))); }
            }
        }
        Ok(())
    }
    fn op(&mut self, op: &Op, a: &[Type], entry: bool) -> R<Option<Type>> {
        let arity = match op { Op::Const { .. } | Op::Read { .. } | Op::Clear { .. } => 0, Op::Group { .. } | Op::Take { .. } | Op::Contract { .. } | Op::Add {} | Op::Sub {} | Op::Mul {} | Op::Div {} | Op::Max {} | Op::Min {} => 2, Op::Concat {} => a.len().max(1), _ => 1 };
        if a.len() != arity { return Err(format!("{} inputs, not {arity}", a.len())); }
        let real = |t: &Type| if t.dtype == DType::I64 { Err("an integer where a real is needed".to_string()) } else { Ok(()) };
        let same = |x: &Type, y: &Type| if x.dtype == y.dtype { Ok(()) } else { Err(format!("{:?} and {:?} mixed: a conversion must be written as a cast", x.dtype, y.dtype)) };
        Ok(Some(match op {
            Op::Const { dtype, value } => { let ok = if *dtype == DType::I64 { value.parse::<i64>().is_ok() } else { value.parse::<f64>().is_ok_and(f64::is_finite) }; if !ok { return Err(format!("{value:?} is not a {dtype:?}")); } ty(*dtype, vec![]) }
            Op::Take { axis } => {
                if a[1].dtype != DType::I64 { return Err("the index must be an integer".into()); }
                if *axis >= a[0].shape.len() { return Err(format!("axis {axis} of a rank {} table", a[0].shape.len())); }
                let mut sh = a[0].shape[..*axis].to_vec(); sh.extend(a[1].shape.clone()); sh.extend(a[0].shape[axis + 1..].to_vec()); ty(a[0].dtype, sh)
            }
            Op::Slice { axis, from, to } => { let mut t = a[0].clone(); let n = known(t.shape.get(*axis).ok_or("no such axis")?)?; if from > to || *to > n { return Err(format!("{from}..{to} outside 0..{n}")); } t.shape[*axis] = Dim::N(to - from); t }
            Op::Reshape { shape } => { let n = a[0].shape.iter().map(known).collect::<R<Vec<_>>>()?.iter().product::<usize>(); if n != shape.iter().product::<usize>() { return Err(format!("{n} elements do not fill {shape:?}")); } fixed(a[0].dtype, shape) }
            Op::Contract { spec: sp } => {
                real(&a[0])?; same(&a[0], &a[1])?; let (ins, out) = spec(sp)?; let mut e: BTreeMap<char, Dim> = BTreeMap::new();
                for (v, t) in ins.iter().zip(a) { if v.len() != t.shape.len() { return Err(format!("{sp}: a rank {} input", t.shape.len())); } for (c, d) in v.iter().zip(&t.shape) { if e.insert(*c, d.clone()).is_some_and(|o| o != *d) { return Err(format!("{sp}: {c} has two extents")); } } }
                ty(a[0].dtype, out.iter().map(|c| e[c].clone()).collect())
            }
            Op::Add {} | Op::Sub {} | Op::Mul {} | Op::Div {} | Op::Max {} | Op::Min {} => {
                same(&a[0], &a[1])?; if matches!(op, Op::Div {} | Op::Max {} | Op::Min {}) { real(&a[0])?; }
                let n = a[0].shape.len().max(a[1].shape.len()); let g = |t: &Type, i: usize| if i + t.shape.len() >= n { t.shape[i + t.shape.len() - n].clone() } else { Dim::N(1) };
                let sh = (0..n).map(|i| match (g(&a[0], i), g(&a[1], i)) { (x, y) if x == y => Ok(x), (Dim::N(1), y) => Ok(y), (x, Dim::N(1)) => Ok(x), (x, y) => Err(format!("extents {x:?} and {y:?} do not align")) }).collect::<R<_>>()?;
                ty(a[0].dtype, sh)
            }
            Op::Map { .. } => { real(&a[0])?; ty(a[0].dtype, a[0].shape.clone()) }
            Op::Reduce { keep, .. } => { real(&a[0])?; let mut t = a[0].clone(); t.shape.pop().ok_or("a scalar has no axis")?; if *keep { t.shape.push(Dim::N(1)); } t }
            Op::Bucket { edges } => { if a[0].dtype != DType::I64 || edges.windows(2).any(|w| w[0] >= w[1]) { return Err("needs integers and ascending edges".into()); } a[0].clone() }
            Op::Select { count, .. } => { real(&a[0])?; if a[0].shape.len() != 1 || *count == Some(0) { return Err("needs a vector of scores and a positive count".into()); } self.fresh += 1; ty(DType::I64, vec![Dim::Sym(format!("selected#{}", self.fresh))]) }
            Op::Concat {} => {
                let f = a.first().ok_or("no inputs")?; let mut n = 0;
                for t in a { real(t)?; same(f, t)?; if t.shape.is_empty() || t.shape[1..] != f.shape[1..] { return Err("shapes differ beyond the first axis".into()); } n += known(&t.shape[0])?; }
                let mut sh = f.shape.clone(); sh[0] = Dim::N(n); ty(f.dtype, sh)
            }
            Op::Group { size, .. } => {
                real(&a[0])?; if a[1].dtype != DType::I64 || a[0].shape.len() != 1 || a[0].shape != a[1].shape || *size == 0 { return Err("needs a vector of values, as many integer keys, and a positive size".into()); }
                fixed(a[0].dtype, &[*size])
            }
            Op::Length {} => { let d = a[0].shape.first().ok_or("a scalar has no length")?; Type { dtype: DType::I64, shape: vec![], counts: Some(d.clone()) } }
            Op::Range {} => ty(DType::I64, vec![a[0].counts.clone().ok_or("range needs a length")?]),
            Op::Cast { to } => ty(*to, a[0].shape.clone()),
            Op::Read { region } => {
                let r = self.region(region, entry)?; self.rep.read.insert(region.clone());
                let mut t = fixed(r.dtype, &r.shape); if r.growth == Growth::Append { t.shape.insert(0, Dim::Sym(format!("length of {region}"))); } t
            }
            Op::Write { region } | Op::Append { region } => {
                let r = self.region(region, entry)?; let append = matches!(op, Op::Append { .. });
                if (r.growth == Growth::Append) != append { return Err(format!("region {region} does not grow this way")); }
                if a[0].dtype != r.dtype || a[0].shape != fixed(r.dtype, &r.shape).shape { return Err(format!("region {region} holds another type")); }
                self.rep.written.insert(region.clone()); return Ok(None);
            }
            Op::Clear { region } => { self.region(region, entry)?; return Ok(None); }
            Op::Call { .. } => unreachable!("handled by the caller"),
        }))
    }
    fn region(&self, n: &str, entry: bool) -> R<Region> {
        if !entry { return Err("definitions are pure: state is read and written in entries".into()); }
        self.m.program.regions.get(n).cloned().ok_or_else(|| format!("region {n} is not declared"))
    }
}
