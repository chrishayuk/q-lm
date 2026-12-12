//! Dense f64 and i64 tensors and the operations on them. Every sum runs in ascending index order.
use crate::ir::*;
use std::rc::Rc;

#[derive(Clone, Debug, PartialEq)]
pub enum Data { F(Vec<f64>), I(Vec<i64>) }
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor { pub shape: Vec<usize>, pub data: Data }
pub type Val = Rc<Tensor>;
pub type R<T> = Result<T, String>;

pub fn size(s: &[usize]) -> usize { s.iter().product() }

impl Tensor {
    pub fn f(shape: Vec<usize>, d: Vec<f64>) -> Tensor { debug_assert_eq!(size(&shape), d.len()); Tensor { shape, data: Data::F(d) } }
    pub fn i(shape: Vec<usize>, d: Vec<i64>) -> Tensor { debug_assert_eq!(size(&shape), d.len()); Tensor { shape, data: Data::I(d) } }
    pub fn fs(&self) -> R<&[f64]> { match &self.data { Data::F(v) => Ok(v), _ => Err("an integer where a real is needed".into()) } }
    pub fn is(&self) -> R<&[i64]> { match &self.data { Data::I(v) => Ok(v), _ => Err("a real where an integer is needed".into()) } }
    pub fn scalar_i(&self) -> R<i64> { let v = self.is()?; if v.len() == 1 { Ok(v[0]) } else { Err("not a scalar".into()) } }
}

fn strides(s: &[usize]) -> Vec<usize> { let mut o = vec![1; s.len()]; for i in (0..s.len().saturating_sub(1)).rev() { o[i] = o[i + 1] * s[i + 1]; } o }

pub fn take(t: &Tensor, ix: &Tensor, axis: usize) -> R<Tensor> {
    if axis >= t.shape.len() { return Err(format!("take: axis {axis} of a rank {} table", t.shape.len())); }
    let (ids, n) = (ix.is()?, t.shape[axis]);
    if let Some(b) = ids.iter().find(|&&i| i < 0 || i as usize >= n) { return Err(format!("take: index {b} outside 0..{n}")); }
    let (outer, inner) = (size(&t.shape[..axis]), size(&t.shape[axis + 1..]));
    let mut shape = t.shape[..axis].to_vec(); shape.extend(&ix.shape); shape.extend(&t.shape[axis + 1..]);
    fn go<T: Copy>(d: &[T], outer: usize, n: usize, inner: usize, ids: &[i64]) -> Vec<T> {
        let mut o = Vec::with_capacity(outer * ids.len() * inner);
        for a in 0..outer { for &i in ids { let s = (a * n + i as usize) * inner; o.extend_from_slice(&d[s..s + inner]); } }
        o
    }
    Ok(Tensor { shape, data: match &t.data { Data::F(d) => Data::F(go(d, outer, n, inner, ids)), Data::I(d) => Data::I(go(d, outer, n, inner, ids)) } })
}

/// Parse `ab,bc->ac` into input and output letters.
pub fn spec(s: &str) -> R<(Vec<Vec<char>>, Vec<char>)> {
    let (l, r) = s.split_once("->").ok_or_else(|| format!("contract: no -> in {s}"))?;
    let ins: Vec<Vec<char>> = l.split(',').map(|x| x.chars().collect()).collect();
    let out: Vec<char> = r.chars().collect();
    if ins.len() != 2 || ins.iter().flatten().chain(&out).any(|c| !c.is_ascii_lowercase()) { return Err(format!("contract: two inputs of letters, not {s}")); }
    for v in ins.iter().chain([&out]) { for (i, c) in v.iter().enumerate() { if v[..i].contains(c) { return Err(format!("contract: {c} repeats in {s}")); } } }
    if let Some(c) = out.iter().find(|c| !ins.iter().any(|v| v.contains(c))) { return Err(format!("contract: {c} only in the output of {s}")); }
    Ok((ins, out))
}

pub fn contract(a: &Tensor, b: &Tensor, s: &str) -> R<Tensor> {
    let (x, y) = (a.fs()?, b.fs()?);
    if s == "i,ij->j" && a.shape.len() == 1 && b.shape.len() == 2 && a.shape[0] == b.shape[0] {
        // the same sums in the same order, row by row (tests: identical to the general loop)
        let n = b.shape[1]; let mut o = vec![0.0; n];
        for (i, &u) in x.iter().enumerate() { for (p, &v) in o.iter_mut().zip(&y[i * n..(i + 1) * n]) { *p += u * v; } }
        return Ok(Tensor::f(vec![n], o));
    }
    contract_general(a, b, s)
}

pub fn contract_general(a: &Tensor, b: &Tensor, s: &str) -> R<Tensor> {
    let (x, y) = (a.fs()?, b.fs()?); let (ins, out) = spec(s)?;
    let mut ext: Vec<(char, usize)> = Vec::new();
    for (v, t) in ins.iter().zip([a, b]) {
        if v.len() != t.shape.len() { return Err(format!("contract {s}: rank {} operand", t.shape.len())); }
        for (&c, &n) in v.iter().zip(&t.shape) { match ext.iter().find(|e| e.0 == c) { Some(e) if e.1 != n => return Err(format!("contract {s}: {c} is {} and {n}", e.1)), Some(_) => {}, None => ext.push((c, n)) } }
    }
    let of = |c: char| ext.iter().find(|e| e.0 == c).map(|e| e.1).unwrap_or(0);
    let mut letters = out.clone(); letters.extend(ext.iter().map(|e| e.0).filter(|c| !out.contains(c)));
    let dims: Vec<usize> = letters.iter().map(|&c| of(c)).collect();
    let step = |v: &[char], sh: &[usize]| -> Vec<usize> { let st = strides(sh); letters.iter().map(|c| v.iter().position(|d| d == c).map_or(0, |i| st[i])).collect() };
    let shape: Vec<usize> = out.iter().map(|&c| of(c)).collect();
    let (sa, sb, so) = (step(&ins[0], &a.shape), step(&ins[1], &b.shape), step(&out, &shape));
    let mut o = vec![0.0; size(&shape)];
    if dims.iter().all(|&d| d > 0) {
        let mut i = vec![0usize; dims.len()];
        'all: loop {
            let at = |s: &[usize]| i.iter().zip(s).map(|(a, b)| a * b).sum::<usize>();
            o[at(&so)] += x[at(&sa)] * y[at(&sb)];
            for k in (0..dims.len()).rev() { i[k] += 1; if i[k] < dims[k] { continue 'all; } i[k] = 0; }
            break;
        }
    }
    Ok(Tensor::f(shape, o))
}

/// Trailing-axis broadcasting; an extent of 1 stretches.
pub fn broadcast(a: &[usize], b: &[usize]) -> R<Vec<usize>> {
    let n = a.len().max(b.len()); let g = |s: &[usize], i: usize| if i + s.len() >= n { s[i + s.len() - n] } else { 1 };
    (0..n).map(|i| match (g(a, i), g(b, i)) { (x, y) if x == y => Ok(x), (1, y) => Ok(y), (x, 1) => Ok(x), _ => Err(format!("shapes {a:?} and {b:?} do not align")) }).collect()
}

pub fn arith(a: &Tensor, b: &Tensor, op: &Op) -> R<Tensor> {
    let shape = broadcast(&a.shape, &b.shape)?; let n = size(&shape); let st = strides(&shape);
    let ix = |s: &[usize], k: usize| -> usize {
        if s == shape.as_slice() { return k; }
        let (own, off) = (strides(s), shape.len() - s.len());
        (0..s.len()).filter(|&i| s[i] != 1).map(|i| (k / st[i + off]) % s[i] * own[i]).sum()
    };
    let data = match (&a.data, &b.data) {
        (Data::F(x), Data::F(y)) => {
            let f: fn(f64, f64) -> f64 = match op { Op::Add {} => |p, q| p + q, Op::Sub {} => |p, q| p - q, Op::Mul {} => |p, q| p * q, Op::Max {} => f64::max, Op::Min {} => f64::min, _ => |p, q| p / q };
            Data::F((0..n).map(|k| f(x[ix(&a.shape, k)], y[ix(&b.shape, k)])).collect())
        }
        (Data::I(x), Data::I(y)) => {
            let f: fn(i64, i64) -> Option<i64> = match op { Op::Add {} => i64::checked_add, Op::Sub {} => i64::checked_sub, Op::Mul {} => i64::checked_mul, _ => return Err("integer division is not defined".into()) };
            Data::I((0..n).map(|k| f(x[ix(&a.shape, k)], y[ix(&b.shape, k)]).ok_or("integer overflow".to_string())).collect::<R<_>>()?)
        }
        _ => return Err("mixed dtypes: a conversion must be written as a cast".into()),
    };
    Ok(Tensor { shape, data })
}

pub fn map(a: &Tensor, f: Func) -> R<Tensor> {
    let g: fn(f64) -> f64 = match f { Func::Neg => |x| -x, Func::Exp => f64::exp, Func::Log => f64::ln, Func::Square => |x| x * x, Func::Sqrt => f64::sqrt, Func::Tanh => f64::tanh, Func::Softplus => |x| if x > 20.0 { x } else { (1.0 + x.exp()).ln() } };
    Ok(Tensor::f(a.shape.clone(), a.fs()?.iter().map(|&x| g(x)).collect()))
}

pub fn reduce(a: &Tensor, f: Red, keep: bool) -> R<Tensor> {
    let n = *a.shape.last().ok_or("reduce: a scalar has no axis")?; let mut shape = a.shape[..a.shape.len() - 1].to_vec(); let m = size(&shape);
    let d = a.fs()?; let o = (0..m).map(|i| { let r = &d[i * n..(i + 1) * n]; match f { Red::Sum => r.iter().fold(0.0, |s, x| s + x), Red::Max => r.iter().cloned().fold(f64::NEG_INFINITY, f64::max) } }).collect();
    if keep { shape.push(1); }
    Ok(Tensor::f(shape, o))
}

pub fn select(s: &Tensor, count: Option<usize>, keep: Keep, ties: Ties) -> R<Tensor> {
    if s.shape.len() != 1 { return Err("select: scores must be a vector".into()); }
    let d = s.fs()?; let mut c: Vec<usize> = (0..d.len()).filter(|&j| d[j].is_finite() && (keep == Keep::Finite || d[j] > 0.0)).collect();
    c.sort_by(|&a, &b| d[b].partial_cmp(&d[a]).expect("finite").then(if ties == Ties::LowestIndex { a.cmp(&b) } else { b.cmp(&a) }));
    c.truncate(count.unwrap_or(usize::MAX));
    Ok(Tensor::i(vec![c.len()], c.into_iter().map(|x| x as i64).collect()))
}

pub fn slice(t: &Tensor, axis: usize, from: usize, to: usize) -> R<Tensor> {
    if axis >= t.shape.len() || from > to || to > t.shape[axis] { return Err("slice: outside the axis".into()); }
    take(t, &Tensor::i(vec![to - from], (from as i64..to as i64).collect()), axis)
}

pub fn concat(v: &[Val]) -> R<Tensor> {
    let tail = v.first().and_then(|t| t.shape.get(1..)).ok_or("concat: needs inputs with an axis")?.to_vec();
    let mut n = 0; let mut o = Vec::new();
    for t in v { if t.shape.is_empty() || t.shape[1..] != tail[..] { return Err("concat: shapes differ beyond the first axis".into()); } n += t.shape[0]; o.extend_from_slice(t.fs()?); }
    let mut shape = vec![n]; shape.extend(tail); Ok(Tensor::f(shape, o))
}
/// Sum or maximum of the values of each key, in ascending order of position.
pub fn group(v: &Tensor, key: &Tensor, f: Red, size: usize) -> R<Tensor> {
    let (v, k) = (v.fs()?, key.is()?); if v.len() != k.len() { return Err("as many keys as values are needed".into()); }
    let mut o = vec![if f == Red::Sum { 0.0 } else { f64::NEG_INFINITY }; size];
    for (x, &i) in v.iter().zip(k) { let c = usize::try_from(i).ok().and_then(|i| o.get_mut(i)).ok_or_else(|| format!("key {i} outside 0..{size}"))?; *c = if f == Red::Sum { *c + x } else { c.max(*x) }; }
    Ok(Tensor::f(vec![size], o))
}
