"""PRE-01 / ARCH-S with q-lm's matched transformer comparators (EVALUATION ONLY: neural comparators trained on the same
data/ts sentences and vocabulary as QLM; they never feed a Q-LM model). Story-context checkpoints (STORY=1 of
q-lm transformer/train.py): input is START before every sentence, END never an input; a candidate's words are scored
after START. Words outside the vocabulary map to PAD, whose logit is masked: in a candidate they are skipped (the
same for every condition of an item).
    python3 v6/pre01_tfm.py N NAME=CKPT_DIR ...     env PRE01_SEED, PRE01_FRESH, PRE01_CTX, PRE01_OUT, TFM_ARCHS=1"""
import json, os, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pre01 as P

torch.set_num_threads(4)
PAD, BOS = 0, 1


class TF:
    def __init__(self, d):
        self.tok = AutoTokenizer.from_pretrained(d); self.m = AutoModelForCausalLM.from_pretrained(d).eval()
        self.idx = self.tok.get_vocab()
        if "nomlp" in d:  # trained with the feed-forward ablated; HF re-creates it at random: zero its output
            for l in self.m.model.layers:
                torch.nn.init.zeros_(l.mlp.down_proj.weight)

    def ids(self, s):
        return [self.idx.get(w, PAD) for w in s.split()]

    def lp(self, ctx, cand):
        ctx = ctx if isinstance(ctx, (list, tuple)) else ([ctx] if ctx else [])
        x = [t for s in ctx for t in [BOS] + self.ids(s)] + [BOS]
        c = self.ids(cand)
        x = (x + c)[-256:]
        with torch.no_grad():
            o = self.m(torch.tensor([x])).logits[0].float()
        o[:, PAD] = -1e9; o[:, BOS] = -1e9
        o = torch.log_softmax(o, -1)
        off = len(x) - len(c)
        return float(sum(o[off - 1 + i, t] for i, t in enumerate(c) if t != PAD))


if __name__ == "__main__":
    n = int(sys.argv[1]); its = P.items(n, int(os.environ.get("PRE01_SEED", "1")))
    for arm in sys.argv[2:]:
        name, d = arm.split("=", 1); tf = TF(d)
        if os.environ.get("TFM_ARCHS"):
            import archs as S
            S.evaluate(tf.lp, name)
        res = []
        for it in its:
            ctx = P.sentences(it, P.MODE)
            raw = [tf.lp(ctx, c) for c in it["cand"]]; pr = [tf.lp([], c) for c in it["cand"]]
            npr = np.mean([[tf.lp(nc, c) for c in it["cand"]] for nc in P.neutral(it)], 0)
            res.append(P.row(raw, pr, list(npr), it))
        P.report(name, res)
        if os.environ.get("PRE01_OUT"):
            with open(os.environ["PRE01_OUT"], "a") as f:
                for it, r in zip(its, res):
                    f.write(json.dumps({"arm": name, "ctx": P.MODE, "story": it["story"], "t": it["t"], **r}) + "\n")
