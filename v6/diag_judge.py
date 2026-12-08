"""Fluency judge for v6/diag_gen.py outputs (EVALUATION ONLY: GPT-2 small, a neural judge that never feeds a Q-LM model).
Per generated sentence: GPT-2's mean NLL (nats/token) of the sentence given its context (the prompt, then the earlier
generated sentences), detokenised (" ," -> ","). Lower = more fluent / plausible to an independent model. Writes the
input rows back with "judge" added.
    q-lm .venv-gpt2 python v6/diag_judge.py IN.jsonl OUT.jsonl"""
import json, re, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)
tok = AutoTokenizer.from_pretrained("openai-community/gpt2"); m = AutoModelForCausalLM.from_pretrained("openai-community/gpt2").eval()


def detok(s):
    s = re.sub(r" ([.,!?;:'])", r"\1", s); s = s.replace(" ' s", "'s").replace("' s ", "'s ")
    return s[:1].upper() + s[1:]


def nll(ctx, sent):
    c = tok.encode(" ".join(detok(x) for x in ctx)) if ctx else [tok.bos_token_id]
    t = tok.encode(" " + detok(sent))
    if not t:
        return None
    x = torch.tensor([(c + t)[-1024:]])
    with torch.no_grad():
        lp = torch.log_softmax(m(x).logits[0].float(), -1)
    off = x.shape[1] - len(t)
    return float(-sum(lp[off - 1 + i, w] for i, w in enumerate(t)) / len(t))


rows = [json.loads(l) for l in open(sys.argv[1])]
with open(sys.argv[2], "w") as f:
    for r in rows:
        if "gens" in r or "gen" in r and isinstance(r["gen"], list):
            ctx = list(r["prompt"]); js = []
            for g in r["gen"]:
                js.append(nll(ctx, g)); ctx.append(g)
            r["judge"] = js
        else:
            r["judge"] = nll(r["ctx"], r["gen"]); r["judge_true"] = nll(r["ctx"], r["true"])
        f.write(json.dumps(r) + "\n")
