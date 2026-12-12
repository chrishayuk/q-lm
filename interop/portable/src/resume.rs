//! A continuation that names what it continues: the artifact's id, the step and every region. Saved, restored into a new
//! machine, and compared bit for bit with the run that was never interrupted.
use crate::{artifact::Artifact, ir::*, run::*, tensor::*, trace::Inputs};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, rc::Rc};

pub fn save(a: &Artifact, m: &Machine) -> Vec<u8> {
    let mut b = format!("qlm-portable-continuation/0\n{}\n{}\n", a.manifest.id.as_deref().expect("sealed"), m.step).into_bytes();
    for v in m.state().values() { // regions in name order; types and names are the program's
        b.extend((v.shape[..].first().copied().unwrap_or(0) as u64).to_le_bytes());
        match &v.data { Data::F(x) => x.iter().for_each(|y| b.extend(y.to_le_bytes())), Data::I(x) => x.iter().for_each(|y| b.extend(y.to_le_bytes())) }
    }
    let h = Sha256::digest(&b); b.extend(h); b
}
pub fn load(a: &Artifact, m: &mut Machine, b: &[u8]) -> R<()> {
    if b.len() < 32 { return Err("continuation: too short".into()); } let (body, h) = b.split_at(b.len() - 32);
    if Sha256::digest(body)[..] != *h { return Err("continuation: does not match its SHA-256".into()); }
    let mut p = body.splitn(4, |&c| c == b'\n'); let mut line = || String::from_utf8_lossy(p.next().unwrap_or(&[])).into_owned();
    if line() != "qlm-portable-continuation/0" { return Err("continuation: another format".into()); }
    if Some(line()) != a.manifest.id { return Err("continuation: made by another artifact".into()); }
    let step = line().parse().map_err(|_| "continuation: bad step")?; let d = p.next().unwrap_or(&[]); let mut at = 0; let mut s = BTreeMap::new();
    let mut word = || { let w = d.get(at..at + 8).ok_or("continuation: too short")?; at += 8; Ok::<[u8; 8], String>(w.try_into().expect("8 bytes")) };
    for (n, r) in &a.manifest.program.regions {
        let first = u64::from_le_bytes(word()?) as usize; let mut sh = r.shape.clone(); if r.growth == Growth::Append { sh.insert(0, first); }
        let k = size(&sh); s.insert(n.clone(), Rc::new(if r.dtype == DType::I64 { Tensor::i(sh, (0..k).map(|_| word().map(i64::from_le_bytes)).collect::<R<_>>()?) } else { Tensor::f(sh, (0..k).map(|_| word().map(f64::from_le_bytes)).collect::<R<_>>()?) }));
    }
    if at != d.len() { return Err("continuation: too long".into()); } m.restore(s, step); Ok(())
}
/// Stop after every third position, save, restore into a new machine, and take the next prediction in both.
pub fn verify(a: &Artifact, inp: &Inputs) -> R<(usize, usize)> {
    let (mut n, mut largest) = (0, 0);
    for q in &inp.sequences {
        let mut m = Machine::new(&a.manifest, a.operands.clone())?;
        for t in 0..q.ids.len() {
            let i = if t == 0 { None } else { Some(q.ids[t - 1]) };
            let other = if t % 3 == 0 { let b = save(a, &m); largest = largest.max(b.len()); let mut r = Machine::new(&a.manifest, a.operands.clone())?; load(a, &mut r, &b)?; if save(a, &r) != b { return Err("saved again, the bytes differ".into()); } Some(r.feed(i, &mut Interpret)?) } else { None };
            let y = m.feed(i, &mut Interpret)?;
            if let Some(o) = other { n += 1; if o.iter().zip(&y).any(|(a, b)| a.fs().unwrap().iter().zip(b.fs().unwrap()).any(|(x, y)| x.to_bits() != y.to_bits())) { return Err(format!("position {t}: the resumed run differs")); } }
        }
    }
    Ok((n, largest))
}
