//! exact_reference CHECKPOINT INPUTS OUT: native `ExactMemory::dist`, and the rows of every context length.
use qlm_portable_experiment::{tensor::Tensor, trace::*};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let ck = qlm_format::Checkpoint::open(&a[1]).expect("checkpoint");
    let m = qlm_block::Sections::from_checkpoint(&ck).expect("sections").exact.expect("an exact memory");
    let inp: Inputs = serde_json::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap(); let mut w = Writer::new(a[3].as_ref()).unwrap();
    for (s, q) in inp.sequences.iter().enumerate() {
        let h: Vec<u32> = q.ids.iter().map(|&x| x as u32).collect();
        for t in 0..h.len() {
            let p = m.dist(&h[..t]).unwrap(); w.put(s, t, "p", &Tensor::f(vec![p.len()], p)).unwrap();
            for l in 1..m.config().order { let r: Vec<i64> = m.key(&h[..t], l).map_or(vec![], |k| m.tables()[l].range(k).map(|i| i as i64).collect()); w.put(s, t, &format!("rows{l}"), &Tensor::i(vec![r.len()], r)).unwrap(); }
        }
    }
    println!("native exact memory of {}: {} rows", a[1].rsplit('/').next().unwrap(), m.tables().iter().map(|o| o.len()).sum::<usize>());
}
