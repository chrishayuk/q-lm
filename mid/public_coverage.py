"""Vocabulary coverage of public word-problem sets by the frozen base: counts only, nothing is solved or tuned.
    python3 mid/public_coverage.py OUT.json"""
import collections, json, re, sys
import xml.etree.ElementTree as ET
sys.path.insert(0, __file__.rsplit("/", 1)[0] + "/../v6")
import ckpt
D = "data/mid/public/"
VOC = set(ckpt.load("ckpt/ctx100k-H1@3+K4@3")[2])
NUM = dict(zero=0, two=2, three=3, four=4, five=5, six=6, seven=7, eight=8, nine=9, ten=10, eleven=11, twelve=12, fifteen=15, sixteen=16, twenty=20)
VALUE = set(NUM.values())
TOK = re.compile(r"\d[\d,]*\.?\d*|[a-z]+(?:'[a-z]+)?|[^\sa-z\d]")


def sets():
    for x in json.load(open(D + "svamp.json")):
        b = x["Body"].strip()
        yield "SVAMP", (b if b[-1:] in ".,?!" else b + " .") + " " + x["Question"]
    for p in ET.parse(D + "asdiv.xml").getroot().iter("Problem"):
        yield "ASDiv", p.find("Body").text + " " + p.find("Question").text
    for l in open(D + "gsm8k_test.jsonl"):
        yield "GSM8K test", json.loads(l)["question"]


res = {}
for name, text in sets():
    r = res.setdefault(name, dict(problems=0, words_all_known=0, numbers_all_sayable=0, both=0, one_unknown_word=0, unknown=collections.Counter(), unknown_tokens=0, tokens=0))
    t = TOK.findall(text.lower())
    nums = [w for w in t if w[0].isdigit()]
    bad = [w for w in t if not w[0].isdigit() and w not in VOC]
    n_ok = all(w.replace(",", "").isdigit() and int(w.replace(",", "")) in VALUE for w in nums)
    r["problems"] += 1
    r["tokens"] += len(t)
    r["unknown_tokens"] += len(bad)
    r["words_all_known"] += not bad
    r["numbers_all_sayable"] += n_ok
    r["both"] += not bad and n_ok
    r["one_unknown_word"] += len(set(bad)) == 1
    r["unknown"].update(set(bad))
for r in res.values():
    r["unknown_types"], r["unknown"] = len(r["unknown"]), r["unknown"].most_common(15)
json.dump(res, open(sys.argv[1], "w"), indent=1)
for k, r in res.items():
    print(k, r)
