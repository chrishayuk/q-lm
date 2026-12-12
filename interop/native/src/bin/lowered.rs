//! lowered ARTIFACT INPUTS OUT: the declared program on native kernels (strict: every definition needs one; with --partial, the rest are interpreted and listed).
use qlm_native_lowering_experiment::Native;
use qlm_portable_experiment::{artifact, trace};
fn main() {
    let a: Vec<String> = std::env::args().collect(); let x = artifact::open(a[1].as_ref()).unwrap_or_else(|e| panic!("refused: {e}"));
    let inp = serde_json::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap(); let mut n = Native::new(a.get(4).map(String::as_str) != Some("--partial"));
    trace::run(&x, &inp, a[3].as_ref(), &mut n, true).unwrap_or_else(|e| panic!("refused: {e}"));
    println!("kernel calls {:?}; without a kernel {:?}", n.calls, n.missed);
}
