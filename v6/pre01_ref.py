"""PRE-01 external reference (EVALUATION TOOL ONLY: a neural comparator, never feeds a Q-LM model). Scores the same
PRE-01 items with GPT-2 to calibrate how hard each distractor type is.   python3 v6/pre01_ref.py N MODEL [MODEL ...]"""
import os, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pre01 as P

n = int(sys.argv[1]); its = P.items(n, int(os.environ.get("PRE01_SEED", "1")))
torch.set_num_threads(4)
for name in sys.argv[2:]:
    tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name).eval()

    def lp(ctx, cand):
        a = tok(tok.bos_token + (" " + ctx if ctx else ""))["input_ids"]; b = tok(" " + cand)["input_ids"]
        with torch.no_grad():
            out = torch.log_softmax(m(torch.tensor([a + b])).logits[0], -1)
        return float(sum(out[len(a) - 1 + i, t] for i, t in enumerate(b)))
    res = []
    for it in its:
        ctx = P.context(it, P.MODE); raw = [lp(ctx, c) for c in it["cand"]]; pr = [lp("", c) for c in it["cand"]]
        npr = np.mean([[lp(" ".join(nc), c) for c in it["cand"]] for nc in P.neutral(it)], 0)
        res.append(P.row(raw, pr, list(npr), it))
    P.report(name.split("/")[-1], res)
    if os.environ.get("PRE01_OUT"):
        import json
        with open(os.environ["PRE01_OUT"], "a") as f:
            for it, x in zip(its, res):
                f.write(json.dumps({"arm": name.split("/")[-1], "ctx": P.MODE, "story": it["story"], "t": it["t"], **x}) + "\n")
