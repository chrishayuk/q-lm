"""ORACLE-GEN judges (EVALUATION ONLY: neural judges that never feed a Q-LM model). Per row of gen.py's outputs, the mean
NLL (nats/token) of the whole continuation given the prompt, detokenised as q-lm-arch v6/diag_judge.py does, under:
  sel  GPT-2 small  - the SELECTING oracle (picks one candidate per story)
  eval GPT-2 medium - the EVALUATING judge, held out from selection (selecting and evaluating with one judge is circular)
    .venv-gpt2/bin/python judge.py OUT.jsonl IN.jsonl ..."""
import json, re, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(1)
J = {n: (AutoTokenizer.from_pretrained(m), AutoModelForCausalLM.from_pretrained(m).eval())
     for n, m in (("sel", "openai-community/gpt2"), ("eval", "openai-community/gpt2-medium"))}


def detok(s):
    s = re.sub(r" ([.,!?;:'])", r"\1", s); s = s.replace(" ' s", "'s").replace("' s ", "'s ").replace(" n't", "n't")
    return s[:1].upper() + s[1:]


def nll(name, ctx, sents):
    tok, m = J[name]
    c = tok.encode(" ".join(detok(x) for x in ctx))
    t = tok.encode(" " + " ".join(detok(x) for x in sents if x))
    if not t:
        return None
    x = torch.tensor([(c + t)[-1024:]])
    with torch.no_grad():
        lp = torch.log_softmax(m(x).logits[0].float(), -1)
    off = x.shape[1] - len(t)
    return float(-sum(lp[off - 1 + i, w] for i, w in enumerate(t)) / len(t))


with open(sys.argv[1], "w") as f:
    for path in sys.argv[2:]:
        for line in open(path):
            r = json.loads(line)
            r["j_sel"] = nll("sel", r["prompt"], r["gen"]); r["j_eval"] = nll("eval", r["prompt"], r["gen"])
            f.write(json.dumps(r) + "\n")
