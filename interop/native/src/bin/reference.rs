//! reference CHECKPOINT INPUTS OUT: native stages of every position (`Model::run`), a set of interventions
//! (`changes.json`) and native replay's answers to them (`expected.json`).
use qlm_block::{provenance::Intervention as Iv, route::{Policy, Slot}, Model};
use qlm_portable_experiment::{tensor::Tensor, trace::*};
use serde_json::{json, Value};
use std::{fs, path::Path};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let m = Model::load(&a[1]).expect("checkpoint");
    let inp: Inputs = serde_json::from_str(&fs::read_to_string(&a[2]).unwrap()).unwrap(); let out = Path::new(&a[3]);
    let mut w = Writer::new(out).unwrap(); let (mut changes, mut expected): (Vec<Value>, Vec<Vec<String>>) = (vec![], vec![]);
    let (v1, dd) = (m.v1(), m.width()); let hx = |v: &[f64]| v.iter().map(|x| hex(*x)).collect::<Vec<_>>();
    for (s, q) in inp.sequences.iter().enumerate() {
        let seq = &q.ids; let tr = m.run(seq, &Policy::Threshold); let ui = m.role_inputs(seq, seq.len(), &Policy::Threshold);
        for t in 0..seq.len() {
            let mut p = |n: &str, d: Vec<f64>| w.put(s, t, n, &Tensor::f(vec![d.len()], d)).unwrap();
            p("scores", m.scores(seq, t, &m.relevance)); p("route_w", tr.routes[t].iter().map(|x| x.weight).collect()); p("r", tr.r[t].clone());
            if m.roles.len() == 2 { p("u_occ", ui[t][0].clone()); p("u_att", ui[t][1].clone()); }
            if let Some(x) = &tr.act[t] { p("mem_w", x.weights.clone()); p("f", tr.f[t].clone()); }
            let z = &tr.z[t * v1..(t + 1) * v1]; p("x", tr.x[t * dd..(t + 1) * dd].to_vec()); p("logits", z.to_vec()); p("logp", z.iter().map(|x| x - tr.lse[t]).collect());
            assert_eq!((z[seq[t]] - tr.lse[t]).to_bits(), tr.logp[t].to_bits());
            let mut i = |n: &str, d: Vec<usize>| w.put(s, t, n, &Tensor::i(vec![d.len()], d.into_iter().map(|x| x as i64).collect())).unwrap();
            i("route_idx", tr.routes[t].iter().map(|x| x.node).collect()); if let Some(x) = &tr.act[t] { i("mem_idx", x.keys.clone()); }
        }
        let mut add = |label: String, iv: Iv, o: Value, p: Value| { let c = m.intervene(&tr, &[iv]); expected.push(hx(&c.logp)); changes.push(json!({"seq": s, "label": label, "overrides": o, "patches": p})); };
        for t in (3..seq.len()).step_by(7) {
            let r = &tr.routes[t];
            if !r.is_empty() {
                let (nodes, ws): (Vec<usize>, Vec<f64>) = r.iter().map(|x| (x.node, x.weight)).unzip(); let j = (t * 7) % (t - 1);
                let mut w2 = ws.clone(); w2[0] = 0.5; add(format!("weight@{t}"), Iv::SetSlotWeight { pos: t, slot: 0, weight: 0.5 }, json!([{"step": t, "stage": "route_w", "reals": hx(&w2)}]), json!([]));
                let mut n2 = nodes; n2[0] = j; add(format!("slot@{t}"), Iv::ReplaceSlot { pos: t, slot: 0, node: j }, json!([{"step": t, "stage": "route_idx", "ints": n2}]), json!([]));
                add(format!("route@{t}"), Iv::SetRoute { pos: t, route: vec![Slot { node: j, weight: 1.0 }] }, json!([{"step": t, "stage": "route_idx", "ints": [j]}, {"step": t, "stage": "route_w", "reals": hx(&[1.0])}]), json!([]));
            }
        }
        if seq.len() < 5 || s % 4 != 0 { continue; } // whole-sequence changes: one set for every fourth sequence
        let t = seq.len() / 2; let (class, n) = (seq[t], m.readout.din + 1);
        let col: Vec<f64> = (0..n).map(|i| 0.9 * m.readout.w[i * v1 + class]).collect();
        add(format!("decoder@{class}"), Iv::DecoderColumn { class, column: col.clone() }, json!([]), json!([{"operand": "w", "axis": 1, "index": class, "reals": hx(&col)}]));
        if let (Some(me), Some(x)) = (&m.memory, &tr.act[t]) {
            let k = x.keys[0]; let val: Vec<f64> = me.vals[k * me.d..(k + 1) * me.d].iter().map(|x| 1.5 * x + 0.1).collect();
            add(format!("memory value@{k}"), Iv::MemoryValue { key: k, value: val.clone() }, json!([]), json!([{"operand": "vals", "axis": 0, "index": k, "reals": hx(&val)}]));
            let k2 = x.keys[1]; let key: Vec<f64> = tr.x[t * dd..t * dd + me.din].iter().map(|x| 0.98 * x).collect();
            add(format!("memory key@{k2}"), Iv::MemoryKey { key: k2, value: key.clone() }, json!([]), json!([{"operand": "keys", "axis": 0, "index": k2, "reals": hx(&key)}]));
        }
    }
    fs::write(out.join("changes.json"), serde_json::to_string(&changes).unwrap()).unwrap(); fs::write(out.join("expected.json"), serde_json::to_string(&expected).unwrap()).unwrap();
    println!("native {}: {} sequences, {} interventions", m.id, inp.sequences.len(), changes.len());
}
