use qlm_portable_experiment::{artifact, check, ir::*, resume, run::{Interpret, Machine}, trace};
use std::{env, fs, path::Path, process::ExitCode};
const USAGE: &str = "portable seal MANIFEST | check MANIFEST | inspect DIR | run DIR INPUTS OUT [--no-reset] | changes DIR INPUTS CHANGES OUT | resume DIR INPUTS [FOREIGN_DIR]";

fn go(a: &[&str]) -> Result<(), String> {
    let text = |p: &str| fs::read_to_string(p).map_err(|e| format!("{p}: {e}"));
    let put = |p: &str, s: String| fs::write(p, s).map_err(|e| format!("{p}: {e}"));
    let inputs = |p: &str| serde_json::from_str::<trace::Inputs>(&text(p)?).map_err(|e| e.to_string());
    match a {
        // the only writer of ids: a manifest built elsewhere is sealed, then checked like any other
        ["seal", p] => { let mut m = artifact::parse(&text(p)?)?; m.id = Some(m.compute_id()); put(p, serde_json::to_string_pretty(&serde_json::to_value(&m).unwrap()).unwrap() + "\n") }
        ["check", p] => { let m = artifact::parse(&text(p)?)?; let r = check::check(&m)?; show(&m, &r); Ok(()) }
        ["inspect", d] => { let x = artifact::open(Path::new(d))?; show(&x.manifest, &x.report); println!("payloads verified: {} operands, {} words", x.operands.len(), x.words.len()); Ok(()) }
        ["run", d, i, o, rest @ ..] => { let x = artifact::open(Path::new(d))?; trace::run(&x, &inputs(i)?, Path::new(o), &mut Interpret, rest != ["--no-reset"]) }
        ["changes", d, i, c, o] => { let x = artifact::open(Path::new(d))?; let ch: Vec<trace::Change> = serde_json::from_str(&text(c)?).map_err(|e| e.to_string())?; put(o, serde_json::to_string(&trace::counterfactuals(&x, &inputs(i)?, &ch, &mut Interpret)?).unwrap()) }
        ["resume", d, i, rest @ ..] => {
            let x = artifact::open(Path::new(d))?; let (n, b) = resume::verify(&x, &inputs(i)?)?; println!("resumed at {n} positions, every output bit-identical; largest continuation {b} bytes");
            let mut m = Machine::new(&x.manifest, x.operands.clone())?; m.feed(None, &mut Interpret)?; let s = resume::save(&x, &m);
            let mut bad = s.clone(); let k = bad.len() - 40; bad[k] ^= 1; println!("flipped bit: {}", resume::load(&x, &mut m, &bad).expect_err("must refuse"));
            for f in rest { let y = artifact::open(Path::new(f))?; let mut o = Machine::new(&y.manifest, y.operands.clone())?; println!("other artifact: {}", resume::load(&y, &mut o, &s).expect_err("must refuse")); } Ok(())
        }
        _ => Err(USAGE.into()),
    }
}
fn show(m: &Manifest, r: &check::Report) {
    println!("{}\nid {}\nprogram {}", m.notice, m.id.as_deref().unwrap_or("?"), m.program_id());
    println!("read {:?}\ncarried {:?}", r.used, m.carried); println!("operations {:?}", r.ops);
    for (n, d) in &m.program.definitions { println!("definition {n} {}", d.id()); }
}
fn main() -> ExitCode { let a: Vec<String> = env::args().skip(1).collect(); match go(&a.iter().map(String::as_str).collect::<Vec<_>>()) { Ok(()) => ExitCode::SUCCESS, Err(e) => { eprintln!("refused: {e}"); ExitCode::FAILURE } } }
