//! A step that fails changes nothing, and a declared limit is a refusal.
use qlm_portable_experiment::{ir::*, run::*, tensor::*};
use std::{collections::BTreeMap, rc::Rc};
fn program(limit: usize) -> Manifest {
    let mut m: Manifest = serde_json::from_value(serde_json::json!({
        "format": FORMAT, "notice": NOTICE, "source": {}, "carried": {}, "vocabulary": {"payload": "", "size": 9, "unit": "word"},
        "numerics": {"storage": "f64", "decode": "f64", "compute": "f64", "accumulate": "f64", "order": "ascending", "state": "f64", "output": "f64", "authority": "test", "tolerance": "0"},
        "operands": {"t": {"dtype": "f64", "shape": [3, 2], "payload": ""}},
        "program": {"definitions": {}, "observe": {}, "regions": {
            "sum": {"dtype": "f64", "shape": [2], "growth": "fixed", "init": "zeros", "reset": "sequence"},
            "seen": {"dtype": "i64", "shape": [], "growth": "append", "init": "empty", "reset": "sequence", "limit": limit}},
            "entries": {"step": {"input": {"name": "x", "below": 9}, "returns": ["b"], "body": [
                {"let": ["s"], "op": "read", "region": "sum"}, {"let": ["one"], "op": "const", "dtype": "f64", "value": "1.0"}, {"let": ["n"], "op": "add", "in": ["s", "one"]}, {"op": "write", "region": "sum", "in": ["n"]},
                {"op": "append", "region": "seen", "in": ["x"]}, {"let": ["h"], "op": "read", "region": "seen"}, {"let": ["u"], "op": "reduce", "func": "sum", "in": ["n"]},
                {"let": ["r"], "op": "take", "axis": 0, "in": ["@t", "x"]}, {"let": ["b"], "op": "add", "in": ["r", "u"]}]}}}
    })).unwrap();
    m.id = Some(m.compute_id()); qlm_portable_experiment::check::check(&m).unwrap(); m
}
#[test]
fn a_failed_step_changes_nothing() {
    let m = program(3); let ops: BTreeMap<String, Val> = [("t".to_string(), Rc::new(Tensor::f(vec![3, 2], vec![0.0; 6])))].into();
    let mut a = Machine::new(&m, ops).unwrap(); a.feed(Some(1), &mut Interpret).unwrap(); let (before, step) = (a.state(), a.step);
    assert!(a.feed(Some(7), &mut Interpret).is_err(), "row 7 of 3, after both regions were written"); assert_eq!(a.state(), before); assert_eq!(a.step, step);
    a.feed(Some(2), &mut Interpret).unwrap(); a.feed(Some(0), &mut Interpret).unwrap(); let full = a.state();
    assert!(a.feed(Some(0), &mut Interpret).unwrap_err().contains("limit of 3")); assert_eq!(a.state(), full);
}
