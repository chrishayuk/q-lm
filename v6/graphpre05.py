"""GRAPH-PRE-05 (2026-12-08, exploratory): can a learned TRANSITION of the state predict what comes next, rather than
what the story is about? PRE-02 predicted the next sentence's representation and learned the topic: its prediction
was as close to a later sentence as to the next (cos 0.595 vs 0.590).

State of a sentence: m = the mean of the frozen first block's standardised output over the rows that have read each of
its words (ARCH-D's s1; the block reads the story's last 3 sentences, so m is contextual). Closed-form operators
(ridge), fitted on training stories 150000-169999 (sentence triples t-1, t, t+1 in one story):
  STATE   m(t+1)        from [m(t), m(t) - m(t-1), 1]                    (PRE-02's target, on these states)
  DELTA   m(t+1) - m(t) from [m(t), m(t) - m(t-1), 1]                    (the change)
  DELTA0  m(t+1) - m(t) from [1]                                          (control: the mean change, no context)
  SAMESTORY  a random OTHER sentence of the same story from the same features (control: story identity, not transition)
  POSITION   m(t+1) from the sentence's index in the story only, 8 buckets (control: position in the story)
Evaluation on PRE-01 items (dev; sets 1 and 2): for each candidate c, its state m(c) is computed in the item's context.
  STATE  score = cos(m_hat, m(c));     DELTA / DELTA0  score = cos(d_hat, m(c) - m(last))
TRUE beats LATER / PAST / OTHER rates and the 4-way choice, against the same rates for cos(m(last), m(c)) (similarity
to the last sentence) as the baseline. No narrative categories: the operators are linear maps of the block's state.
    python3 v6/graphpre05.py N [SEED ...]       -> runs/graphpre/pre05-sS.json
Prototype status: experiment harness (labelled research spike)."""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
_argv = sys.argv; sys.argv = ["archd"]
import archd as AD  # noqa: E402  (imports gen003: changes directory to the repository root)
sys.argv = _argv
import pre01 as P  # noqa: E402
import gmscore as GM  # noqa: E402
import core  # noqa: E402

G3 = AD.G3
# The state's producer: an archd state file; only its standardisation (mu2, sd2) and its base are used. Default: the
# dv3 lineage (archd-d1); GP_STATE=runs/explore/archd-base-dv3c.npz is the clean (no class-C credit) dv3c lineage,
# made by `python3 v6/graphpre05.py --make-base BASE NAME`.
STATE = os.environ.get("GP_STATE", "runs/explore/archd-d1.npz")
BASE = str(np.load(STATE)["base"])


def sent_means(fr, lens):
    """Per sentence: mean of S1 over rows 1..len (the rows whose current word is the sentence's own word)."""
    off = np.r_[0, np.cumsum(lens)]
    return np.stack([fr.S1[off[i] + 1:off[i + 1]].mean(0) for i in range(len(lens))])


def train_triples():
    class _A:
        slice, base = "150000:170000", BASE
    AD.A = _A
    st1 = AD.load_base(_A.base); win = int(st1["win"])
    a_, b_ = map(int, _A.slice.split(":")); END = len(core.vocab)
    lines = open("data/ts/train.txt").read().split("\n")[a_:b_]
    sids = [int(x) for x in open("data/ts/train.txt.story")][a_:b_]
    tr, sid = [], []
    for l, s_ in zip(lines, sids):
        ws = l.split()
        if ws and all(w in core.wid for w in ws):
            tr.append([core.wid[w] for w in ws] + [END]); sid.append(s_)
    _, _, norm2, _, _ = AD.load(STATE)
    fr = AD.Frame(G3.frame(G3.pairs_safe(tr), tr, G3.pF), tr, sid, st1, win, norm2=norm2)
    M = sent_means(fr, [len(s) for s in tr]); sid = np.asarray(sid)
    i = np.flatnonzero((sid[1:-1] == sid[:-2]) & (sid[1:-1] == sid[2:])) + 1
    # controls: a random OTHER sentence of the same story (not t, not t+1), and the sentence's index in its story
    rng = np.random.default_rng(7); start = {}; pos = np.zeros(len(sid), dtype=int)
    for j, s_ in enumerate(sid):
        start.setdefault(s_, j); pos[j] = j - start[s_]
    end = {s_: j for j, s_ in enumerate(sid)}
    other = []
    for j in i:
        c = [k for k in range(start[sid[j]], end[sid[j]] + 1) if k not in (j, j + 1)]
        other.append(c[int(rng.integers(len(c)))] if c else j + 1)
    return M[i - 1], M[i], M[i + 1], M[np.asarray(other)], pos[i]


def ridge(X, Y, lam=1.0):
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ Y)


def feats(mp, mc):
    return np.concatenate([mc, mc - mp, [1.0]])


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def make_base(base, name):
    """A base-only archd state (no second block): the base path and the standardisation of its first-block output on
    the training slice (as archd.fit computes it)."""
    class _A:
        slice, base_ = "150000:170000", base
    _A.base = base; AD.A = _A
    st1 = AD.load_base(base); win = int(st1["win"]); tr = AD.train_frame(st1, win, False)
    np.savez(f"runs/explore/archd-{name}.npz", arm=np.array("base"), base=np.array(base), mu2=tr.mu2, sd2=tr.sd2)
    print(f"runs/explore/archd-{name}.npz: base {base}, {tr.n} training rows")


if __name__ == "__main__" and sys.argv[1] == "--make-base":
    make_base(sys.argv[2], sys.argv[3]); sys.exit(0)

if __name__ == "__main__":
    os.makedirs(os.environ.get("GP_OUT", "runs/graphpre"), exist_ok=True)
    n = int(sys.argv[1]); seeds = [int(s) for s in sys.argv[2:]] or [1]
    t0 = time.time(); Mp, Mc, Mn, Mo, pos = train_triples()
    X = np.stack([feats(a, b) for a, b in zip(Mp, Mc)])
    NB = 8
    Xp = np.eye(NB)[np.minimum(pos, NB - 1)]
    ops = {"STATE": ridge(X, Mn), "DELTA": ridge(X, Mn - Mc), "SAMESTORY": ridge(X, Mo), "POSITION": ridge(Xp, Mn)}
    d0 = (Mn - Mc).mean(0)
    print(f"{len(X)} training triples ({time.time() - t0:.0f}s); fit R2 STATE "
          f"{1 - ((X @ ops['STATE'] - Mn) ** 2).sum() / ((Mn - Mn.mean(0)) ** 2).sum():.3f} DELTA "
          f"{1 - ((X @ ops['DELTA'] - (Mn - Mc)) ** 2).sum() / (((Mn - Mc) - d0) ** 2).sum():.3f}", flush=True)
    gm = AD.GenModel2(STATE)

    def m_of(ids):
        _, X2 = gm._block1(list(ids) + [G3.V])
        return ((X2[1:len(ids) + 1] - gm.mu2) / gm.sd2).mean(0)
    for seed in seeds:
        if seed != 1:
            os.environ["PRE01_FRESH"] = "1"
        its = P.items(n, seed); os.environ.pop("PRE01_FRESH", None)
        sc = {k: [] for k in ("LAST", "STATE", "DELTA", "DELTA0", "SAMESTORY", "POSITION")}
        for it in its:
            gm.reset(); ms = []
            for s in it["ctx"]:
                ms.append(m_of(GM.ids(s))); gm.push(GM.ids(s))
            mc = [m_of(GM.ids(c)) for c in it["cand"]]
            f = feats(ms[-2], ms[-1])
            mh, dh = f @ ops["STATE"], f @ ops["DELTA"]
            sc["LAST"].append([cos(ms[-1], m) for m in mc])
            sc["STATE"].append([cos(mh, m) for m in mc])
            sc["DELTA"].append([cos(dh, m - ms[-1]) for m in mc])
            sc["DELTA0"].append([cos(d0, m - ms[-1]) for m in mc])
            so, po = f @ ops["SAMESTORY"], np.eye(NB)[min(len(ms) - 1, NB - 1)] @ ops["POSITION"]
            sc["SAMESTORY"].append([cos(so, m) for m in mc])
            sc["POSITION"].append([cos(po, m) for m in mc])
        out = {}
        for k, v in sc.items():
            v = np.array(v)
            out[k] = {"4way": float((v.argmax(1) == 0).mean()), **{f"TRUE>{nm}": float((v[:, 0] > v[:, i]).mean())
                                                                 for i, nm in enumerate(P.KINDS) if i}}
            print(f"set {seed} {k:6s} " + " ".join(f"{a} {b:.3f}" for a, b in out[k].items()), flush=True)
        json.dump({"n": len(its), "seed": seed, **out}, open(f"{os.environ.get('GP_OUT', 'runs/graphpre')}/pre05-s{seed}.json", "w"), indent=1)
        with open(f"{os.environ.get('GP_OUT', 'runs/graphpre')}/pre05-s{seed}.jsonl", "w") as fo:  # per item, for combination with LM scores
            for j, it in enumerate(its):
                fo.write(json.dumps({"story": it["story"], "t": it["t"], **{k: v[j] for k, v in sc.items()}}) + "\n")
