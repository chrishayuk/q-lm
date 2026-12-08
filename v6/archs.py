"""ARCH-S (2026-12-07, diagnostic only; no training): does the model's representation of a sentence distinguish matched
sentences with different structure? Crossed 2x2 items: contexts A, B (matched vocabulary) and continuations cA, cB, each
natural after only one context. Correct iff  lp(cA|A) + lp(cB|B) > lp(cB|A) + lp(cA|B); every prior cancels, only the
interaction of context structure and continuation remains. Chance 0.5.
Categories: arg (argument order) and order (event order) have IDENTICAL word bags in A and B, so an order-free model is
at exactly 0.5; neg, modal, state, cause differ by a word and can partly be solved by lexical association.
    python3 v6/archs.py ARM=SPEC ...          (QLM backends)
    PY_GPT2 python3 v6/archs.py --gpt2 MODEL   (evaluation-only comparator)       env ARCHS_OUT (jsonl)"""
import itertools, json, os, sys
import numpy as np

NAMES = [("lucy", "tom"), ("lily", "ben"), ("sam", "mia"), ("max", "anna"), ("tim", "sue"), ("jack", "kate")]
OBJS = ["ball", "doll", "kite", "book", "toy", "teddy"]

T = {
    "arg": [
        ("{x} gave {y} a {o} .", "{y} gave {x} a {o} .", '{y} said , " thank you , {x} ! "', '{x} said , " thank you , {y} ! "'),
        ("{x} helped {y} find the {o} .", "{y} helped {x} find the {o} .", "{y} hugged {x} and said thank you .", "{x} hugged {y} and said thank you ."),
        ("{x} chased {y} around the park .", "{y} chased {x} around the park .", "{y} ran away from {x} .", "{x} ran away from {y} ."),
        ("{x} pushed {y} and {y} fell down .", "{y} pushed {x} and {x} fell down .", "{y} started to cry .", "{x} started to cry ."),
    ],
    "order": [
        ("{x} went to the park . then {x} went home .", "{x} went home . then {x} went to the park .",
         "at home , {x} took a nap .", "at the park , {x} played on the swing ."),
        ("{x} put the {o} in the box . then {x} took the {o} out of the box .", "{x} took the {o} out of the box . then {x} put the {o} in the box .",
         "now the {o} was on the floor .", "now the {o} was in the box ."),
        ("{x} opened the door . then {x} closed the door .", "{x} closed the door . then {x} opened the door .",
         "now the door was closed .", "now the door was open ."),
        ("{x} was sad . then {x} got a {o} .", "{x} got a {o} . then {x} was sad .", "now {x} was happy .", "{x} did not like the {o} ."),
    ],
    "neg": [
        ("{x} found the {o} .", "{x} could not find the {o} .", "{x} was very happy .", "{x} was very sad ."),
        ("{x} liked the {o} .", "{x} did not like the {o} .", "{x} wanted to keep it .", "{x} wanted to throw it away ."),
        ("{x} was hungry .", "{x} was not hungry .", "{x} ate all the food .", "{x} did not eat the food ."),
    ],
    "modal": [
        ("{x} opened the box .", "{x} wanted to open the box .", "inside the box was a {o} .", "but the box was too hard to open ."),
        ("{x} climbed the tree .", "{x} wanted to climb the tree .", "from the top , {x} could see the park .", "but the tree was too tall ."),
        ("{x} found the {o} .", "{x} wanted to find the {o} .", "{x} was happy to have it back .", "{x} looked everywhere for it ."),
    ],
    "state": [
        ("the door was open .", "the door was closed .", "the cat walked in .", "the cat could not get in ."),
        ("the light was on .", "the light was off .", "{x} could see everything .", "{x} could not see anything ."),
        ("the box was full .", "the box was empty .", "{x} took a {o} out of the box .", "there was nothing inside ."),
    ],
    "cause": [
        ("{x} cried because the dog barked .", "the dog barked because {x} cried .", "the dog was very loud .", "{x} was very loud ."),
        ("the {o} broke because {x} dropped it .", "{x} dropped the {o} because it broke .", "{x} said sorry to mom .", "{x} was sad that it was broken ."),
    ],
}


def items():
    out = []
    for cat, ts in T.items():
        for ti, t in enumerate(ts):
            seen = set()
            for (x, y), o in itertools.product(NAMES, OBJS):
                f = [s.format(x=x, y=y, o=o) for s in t]
                if tuple(f) in seen:
                    continue
                seen.add(tuple(f)); out.append((cat, ti, f))
    return out


def evaluate(lp, name):
    res = {}
    rows = []
    for cat, ti, (a, b, ca, cb) in items():
        m = lp(a, ca) + lp(b, cb) - lp(a, cb) - lp(b, ca)
        res.setdefault(cat, []).append(m); rows.append({"arm": name, "cat": cat, "t": ti, "margin": m})
    line = f"{name:12s}"
    for cat, ms in res.items():
        ms = np.array(ms); line += f" | {cat} {(ms > 0).mean():.2f} ({ms.mean():+.2f})"
    allm = np.concatenate([np.array(v) for v in res.values()])
    bagfree = np.concatenate([np.array(res[c]) for c in ("arg", "order")])
    print(line + f" || bag-identical {(bagfree > 0).mean():.2f} all {(allm > 0).mean():.2f}", flush=True)
    if os.environ.get("ARCHS_OUT"):
        with open(os.environ["ARCHS_OUT"], "a") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    if sys.argv[1] == "--gpt2":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(4)
        for name in sys.argv[2:]:
            tok = AutoTokenizer.from_pretrained(name); m = AutoModelForCausalLM.from_pretrained(name).eval()

            def lp(ctx, cand):
                a = tok(tok.bos_token + " " + ctx)["input_ids"]; b = tok(" " + cand)["input_ids"]
                with torch.no_grad():
                    o = torch.log_softmax(m(torch.tensor([a + b])).logits[0], -1)
                return float(sum(o[len(a) - 1 + i, t] for i, t in enumerate(b)))
            evaluate(lp, name.split("/")[-1])
    else:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import lamdev as LD
        import pre01 as P
        for arm in sys.argv[1:]:
            name, spec = arm.split("=", 1); be = LD.load(spec)
            evaluate(lambda c, x: P.score(be, c, x), name)
