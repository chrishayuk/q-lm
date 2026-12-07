"""ARCH-040 dev: answers generated through the language interface (greedy, as the benchmark adapter), on dev data only:
the quantitative corpus's held-out-phrasing dev set, GSM8K and SVAMP TRAIN splits (never their test items), and
self-generated arithmetic in the bare-question format. Reports answer found (any number generated), first-number exact
and last-number exact (GSM8K's flexible extraction takes the last number).
    python3 v6/numdev.py SPEC [N]"""
import json
import random
import re
import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
import lamdev as LD  # noqa: E402
import numop  # noqa: E402

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def arith(n, seed=5):
    rng = random.Random(seed); out = []
    for _ in range(n):
        d = rng.choice([2, 3, 4]); op = rng.choice(["plus", "minus", "times"])
        a, b = rng.randint(10 ** (d - 1), 10 ** d - 1), rng.randint(10 ** (d - 1), 10 ** d - 1)
        if op == "times":
            b = rng.randint(2, 99)
        v = {"plus": a + b, "minus": a - b, "times": a * b}[op]
        out.append((f"What is {a} {op} {b}?", float(v)))
    return out


def main(spec, n):
    be = LD.load(spec)
    sets = {"numdev": [(json.loads(x)["text"], float(json.loads(x)["answer"]))
                       for x in open("runs/explore/arch039-num3-dev.jsonl")][:n],
            "gsm8k-train": numop.load_items("gsm8k-train")[:n], "svamp-train": numop.load_items("svamp-train")[:n],
            "arith-own": arith(n)}
    for name, items in sets.items():
        found = first = last = 0
        for q, ans in items:
            ctx = be.encode(f"Question: {q}\nAnswer:"); s = be.session(len(ctx) + 30)
            for t in ctx:
                s.push_unscored(t)
            gen = []
            for _ in range(24):
                t = int(np.argmax(s.next_log_probs())); gen.append(t); s.push_unscored(t)
            a_, b_ = be.decode(list(ctx)), be.decode(list(ctx) + gen)
            text = (b_[len(a_):] if b_.startswith(a_) else be.decode(gen)).split("question")[0]
            nums = [float(x.replace(",", "")) for x in NUM.findall(text)]
            found += bool(nums); first += bool(nums) and abs(nums[0] - ans) < 1e-6
            last += bool(nums) and abs(nums[-1] - ans) < 1e-6
        k = len(items)
        print(f"{name}: n {k} found {found / k:.3f} first {first / k:.3f} last {last / k:.3f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200)
