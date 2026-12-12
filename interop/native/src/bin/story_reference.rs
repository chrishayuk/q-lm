//! story_reference CHECKPOINT INPUTS OUT: native `StorySession`, token by token, and `Model::run` for the routes and reads.
use qlm_block::{route::Policy, story::{StoryLimits, StorySession}, Model};
use qlm_portable_experiment::{tensor::Tensor, trace::*};
use std::path::Path;
fn main() {
    let a: Vec<String> = std::env::args().collect(); let ck = qlm_format::Checkpoint::open(&a[1]).expect("checkpoint"); let m = Model::from_checkpoint_base_only(&ck).expect("base model"); let mem = m.story.as_ref().expect("story memory");
    let inp: Inputs = serde_json::from_str(&std::fs::read_to_string(&a[2]).unwrap()).unwrap(); let mut w = Writer::new(Path::new(&a[3])).unwrap();
    let (v1, d) = (m.v1(), m.d()); let (stop, p) = (&mem.stop, mem.params);
    for (s, q) in inp.sequences.iter().enumerate() {
        let mut st = StorySession::new(&m, Policy::Threshold, StoryLimits { max_tokens: q.ids.len() }).unwrap(); let mut t = 0;
        for sent in q.ids.split_inclusive(|&x| x == inp.end) {
            let tr = m.run(sent, &Policy::Threshold); let k = mem.sentence_terms(st.state());
            let trig: Vec<f64> = match &k.trigger { Some(qlm_block::correct::Evidence::Dense(v)) => v.iter().map(|x| p.trigger * x).collect(), None => vec![0.0; v1], _ => panic!("sparse") };
            let cache: Vec<f64> = (0..v1).map(|i| (if stop[i] { p.cache_stop } else { p.cache_content }) * (st.state().count(i) as f64).ln_1p()).collect();
            let signed: Vec<f64> = k.signed.as_ref().map_or(vec![0.0; v1], |v| v.iter().map(|x| p.signed * x).collect());
            for i in 0..sent.len() {
                let mut f = |n: &str, v: Vec<f64>| w.put(s, t, n, &Tensor::f(vec![v.len()], v)).unwrap(); let x = st.readout_input();
                if m.story_read.is_none() { assert_eq!(tr.x[i * m.width()..(i + 1) * m.width()], x[..], "the session and the whole run agree"); }
                f("scores", m.scores(sent, i, &m.relevance)); f("route_w", tr.routes[i].iter().map(|x| x.weight).collect()); f("r", x[d..2 * d].to_vec()); f("x", x);
                f("logits", st.base_logits()); f("logp", st.next_log_probs()); f("trigger", trig.clone()); f("cache", cache.clone()); f("signed", signed.clone());
                let r: Vec<i64> = tr.routes[i].iter().map(|x| x.node as i64).collect(); w.put(s, t, "route_idx", &Tensor::i(vec![r.len()], r)).unwrap();
                st.push_unscored(sent[i]).unwrap(); t += 1;
            }
        }
    }
    println!("native {}: {} stories", m.id, inp.sequences.len());
}
