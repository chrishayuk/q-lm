//! Declared definitions against the native kernels they stand for, on inputs built to tie. No checkpoint is needed.
use qlm_block::{address::Relevance, memory::Memory, route::{threshold_route}, Addressing, AttentionConfig, Hmm};
use qlm_native_lowering_experiment::Native;
use qlm_portable_experiment::{ir::*, run::{Interpret, Lower, Machine}, tensor::*};
use std::{collections::BTreeMap, rc::Rc};
fn defs() -> BTreeMap<String, Definition> { serde_json::from_str(include_str!("definitions.json")).unwrap() }
fn f(shape: &[usize], d: Vec<f64>) -> Val { Rc::new(Tensor::f(shape.to_vec(), d)) }
fn i(d: &[i64]) -> Val { Rc::new(Tensor::i(vec![d.len()], d.to_vec())) }
/// Run one definition's body in the interpreter: a program whose only step calls it on operands.
fn interpret(name: &str, args: &[Val], extra: &[&str]) -> Vec<Val> {
    let all = defs(); let d = all[name].clone(); let mut used = BTreeMap::from([(name.to_string(), d.clone())]); for e in extra { used.insert(e.to_string(), all[*e].clone()); }
    let body = vec![Stmt { out: d.returns.clone(), args: (0..args.len()).map(|k| format!("@a{k}")).collect(), op: Op::Call { def: name.into(), label: None } }];
    let num: Numerics = serde_json::from_value(serde_json::json!({"storage":"f64","decode":"f64","compute":"f64","accumulate":"f64","order":"ascending","state":"f64","output":"f64","authority":"test","tolerance":"0"})).unwrap();
    let m = Manifest { format: FORMAT.into(), notice: NOTICE.into(), source: serde_json::Value::Null, numerics: num, vocabulary: Vocabulary { payload: "".into(), size: 0, unit: "".into(), end: None, start: None }, operands: BTreeMap::new(), carried: BTreeMap::new(),
        program: Program { regions: BTreeMap::new(), definitions: used, entries: BTreeMap::from([("begin".into(), Entry { input: None, body, returns: d.returns.clone() })]), observe: BTreeMap::new() }, id: None };
    Machine::new(&m, args.iter().enumerate().map(|(k, v)| (format!("a{k}"), v.clone())).collect()).unwrap().enter("begin", None, &mut Interpret).unwrap()
}
#[test]
fn equidistant_memory_keys_go_to_the_lowest_index() {
    // u = 0 and the keys are the signed axes: eight keys at distance exactly 1, four kept; then two nearer keys in front
    let axes = |d: usize| -> Vec<f64> { (0..2 * d).flat_map(|k| (0..d).map(move |j| if j == k / 2 { if k % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 })).collect() };
    let mut near = axes(4); near.extend([0.5, 0.0, 0.0, 0.0, 0.0, -0.5, 0.0, 0.0]);
    for (keys, want) in [(axes(4), vec![0, 1, 2, 3]), (near, vec![8, 9, 0, 1])] {
        let n = keys.len() / 4; let vals: Vec<f64> = (0..n * 3).map(|x| x as f64 * 0.37 - 2.0).collect();
        let m = Memory::new(4, 3, keys.clone(), vals.clone(), 0.7, 4).v2(); let a = m.activate(&[0.0; 4]); assert_eq!(a.keys, want);
        let r = interpret("nearest_memory", &[f(&[4], vec![0.0; 4]), f(&[n, 4], keys), f(&[n, 3], vals), f(&[1], vec![0.7])], &[]);
        assert_eq!(r[0].is().unwrap(), a.keys.iter().map(|&k| k as i64).collect::<Vec<_>>()); assert_eq!(r[1].fs().unwrap(), a.weights); assert_eq!(r[2].fs().unwrap(), m.output(&a));
    }
}
#[test]
fn fewer_keys_than_the_budget() {
    let m = Memory::new(1, 1, vec![1.0, 2.0], vec![5.0, 7.0], 1.0, 4).v2(); let a = m.activate(&[0.0]);
    let r = interpret("nearest_memory", &[f(&[1], vec![0.0]), f(&[2, 1], vec![1.0, 2.0]), f(&[2, 1], vec![5.0, 7.0]), f(&[1], vec![1.0])], &[]);
    assert_eq!((r[0].is().unwrap().len(), r[1].fs().unwrap()), (2, a.weights.as_slice()));
}
#[test]
fn routes_tie_at_the_budget_and_drop_what_is_not_positive() {
    for s in [vec![2.0, 2.0, 2.0, 2.0, 2.0, 2.0], vec![1.0, 3.0, 1.0, 1.0, 1.0, 1.0], vec![0.0, -0.0, -1.0], vec![], vec![0.0, 1e-300, 5.0], vec![-3.0, 2.0, f64::NEG_INFINITY]] {
        for (name, cfg) in [("route_damped", AttentionConfig::legacy(4)), ("route_softmax", AttentionConfig { selection: qlm_block::Selection::All, weighting: qlm_block::Weighting::Softmax { temp: 1.0 }, ..AttentionConfig::legacy(4) })] {
            let n = cfg.weigh(&s); let r = interpret(name, &[f(&[s.len()], s.clone())], &[]);
            assert_eq!(r[0].is().unwrap(), n.iter().map(|x| x.0 as i64).collect::<Vec<_>>(), "{name} {s:?}"); assert_eq!(r[1].fs().unwrap(), n.iter().map(|x| x.1).collect::<Vec<_>>(), "{name} {s:?}");
        }
        assert_eq!(threshold_route(&s, 4).iter().map(|x| x.node).collect::<Vec<_>>(), AttentionConfig::legacy(4).weigh(&s).iter().map(|x| x.0).collect::<Vec<_>>());
    }
}
#[test]
fn repeated_words_tie_in_the_address() {
    let (q1, v) = (3, 5); let eq1: Vec<f64> = (0..v).flat_map(|t| [0.3 * t as f64, 0.7 - 0.2 * t as f64, 1.0]).collect(); let m: Vec<f64> = (0..9).map(|x| 0.11 * x as f64 - 0.4).collect(); let (bb, qb): (Vec<f64>, Vec<f64>) = (vec![0.5, 0.2, 0.1, -0.3], (0..12).map(|x| 0.05 * x as f64).collect());
    let ad = Addressing { q1, eq1: eq1.clone(), bands: [1, 3, 7] }; let hist = [2usize; 12]; let mut seq = hist.to_vec(); seq.push(4); let h: Vec<i64> = hist.iter().map(|&x| x as i64).collect();
    let base = [Rc::new(Tensor::i(vec![], vec![4])), i(&h), f(&[v, q1], eq1), f(&[q1, q1], m.clone()), f(&[4], bb.clone())];
    let n = ad.scores(4, &seq, 13, &Relevance { m: m.clone(), bb: bb.clone().try_into().unwrap(), qb: None }); assert_eq!(n[0], n[4], "five words beyond distance 7 tie"); assert_eq!(interpret("address", &base, &[])[0].fs().unwrap(), n);
    let mut a = base.to_vec(); a.push(f(&[4, q1], qb.clone())); let n = ad.scores(4, &seq, 13, &Relevance { m, bb: bb.try_into().unwrap(), qb: Some(qb) }); assert_eq!(interpret("address_by_query", &a, &[])[0].fs().unwrap(), n);
}
#[test]
fn the_filter_is_the_native_one() {
    let (a, e) = (vec![0.9, 0.1, 0.3, 0.7], vec![0.2, 0.5, 0.3, 0.6, 0.0, 0.4]); let h = Hmm::new(2, 3, vec![0.5, 0.5], a.clone(), e.clone()); let (mut pred, mut post) = (vec![0.25, 0.75], vec![0.0; 2]); h.filter_step(&mut pred, &mut post, 1);
    let r = interpret("hmm_filter", &[f(&[2], vec![0.25, 0.75]), Rc::new(Tensor::i(vec![], vec![1])), f(&[2, 2], a), f(&[2, 3], e)], &[]); assert_eq!((r[0].fs().unwrap(), r[1].fs().unwrap()), (post.as_slice(), pred.as_slice()));
}
#[test]
fn a_changed_body_has_no_kernel() {
    let mut d = defs().remove("route_damped").unwrap(); let arg = [f(&[3], vec![1.0, 2.0, 3.0])]; assert!(Native::new(true).call(&d.id(), &arg).unwrap().is_ok());
    for s in &mut d.body { if let Op::Select { ties, .. } = &mut s.op { *ties = Ties::HighestIndex; } }
    assert!(Native::new(true).call(&d.id(), &arg).unwrap().unwrap_err().contains("no qualified kernel")); assert!(Native::new(false).call(&d.id(), &arg).is_none());
}
#[test]
fn a_lookup_in_sorted_keys_is_the_scan_and_unsorted_keys_are_refused() {
    let key = |k: i64| Rc::new(Tensor::i(vec![], vec![k])); let big = 1i64 << 55; let keys = |v: Vec<i64>| Rc::new(Tensor::i(vec![v.len()], v)); let sorted = keys(vec![0, 3, 3, 3, 7, big, big, big + 1]);
    for k in [0, 3, 4, 7, big - 1, big, big + 1, big + 2, -1] {
        let arg = [sorted.clone(), key(k)]; let id = defs()["find_rows"].id(); let fast = Native::new(true).call(&id, &arg).unwrap().unwrap();
        assert_eq!(interpret("find_rows", &arg, &[])[0].is().unwrap(), fast[0].is().unwrap(), "key {k}");
    }
    let d = defs().remove("find_rows").unwrap(); assert!(Native::new(true).call(&d.id(), &[keys(vec![3, 0, 3]), key(3)]).unwrap().unwrap_err().contains("not sorted"));
}
