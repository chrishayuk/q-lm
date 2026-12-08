"""GPT-2 judge for v6/archgen.py output (EVALUATION TOOL ONLY: never feeds a Q-LM model). Per story: mean log p per
GPT-2 token of the generated sentences given the prompt and the earlier generated sentences (higher = more fluent and
coherent to the judge), and the same for the generated sentences each alone (context gain = in-story - alone).
    PY_GPT2 python3 v6/archgen_judge.py MODEL FILE.jsonl ..."""
import json, sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(sys.argv[1]); m = AutoModelForCausalLM.from_pretrained(sys.argv[1]).eval()


def lp(ctx, text):
    a = tok(tok.bos_token + (" " + ctx if ctx else ""))["input_ids"]; b = tok(" " + text)["input_ids"]
    with torch.no_grad():
        o = torch.log_softmax(m(torch.tensor([a + b])).logits[0], -1)
    return float(sum(o[len(a) - 1 + i, t] for i, t in enumerate(b))), len(b)


for f in sys.argv[2:]:
    ins, alone = [], []
    for l in open(f):
        r = json.loads(l); ctx = " ".join(r["prompt"])
        a = b = n = 0
        for s in r["gen"]:
            x, k = lp(ctx, s); y, _ = lp("", s); a += x; b += y; n += k; ctx += " " + s
        ins.append(a / n); alone.append(b / n)
    ins, alone = np.array(ins), np.array(alone)
    print(f"{f}: in-story {ins.mean():.3f}±{ins.std() / np.sqrt(len(ins)):.3f}  alone {alone.mean():.3f}  context gain {(ins - alone).mean():+.3f}", flush=True)
