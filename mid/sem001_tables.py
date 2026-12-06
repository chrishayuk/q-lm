"""MID-SEM-001: tables from an evaluation file (answers, traces, by documents needed, names, pronouns, ambiguity). python3 mid/sem001_tables.py FILE"""
import collections, json, sys
r = json.load(open(sys.argv[1]))
st = {s["id"]: s for s in r["stories"]}
m = lambda rows, k: f"{sum(x[k] for x in rows) / len(rows):.3f}" if rows else "  -  "
groups = collections.Counter(s["needs"] for s in st.values())
print("stories by documents needed:", dict(groups), "| pronoun", sum(s["pronoun"] for s in st.values()), "| unseen names", sum(s["unseen"] for s in st.values()))
sub = {"all": lambda s: True, "one learner": lambda s: len(s["needs"]) == 1, "several learners": lambda s: len(s["needs"]) > 1, "needs A,B,C": lambda s: s["needs"] == "ABC",
       "seen names": lambda s: not s["unseen"], "unseen names": lambda s: s["unseen"], "pronoun": lambda s: s["pronoun"], "no pronoun": lambda s: not s["pronoun"]}
for k, f in sub.items():
    print(f"\n{k} (n={sum(f(s) for s in st.values())}): answer / states / trace")
    for name, rows in r["systems"].items():
        rr = [x for x in rows if f(st[x["id"]])]
        print(f"  {name:24s} {m(rr, 'answer')} {m(rr, 'states')} {m(rr, 'trace')}")
print("\nby documents needed, answer (trace):")
names = list(r["systems"])
print(" " * 8 + "".join(f"{n[:14]:>16s}" for n in names))
for g in sorted(groups, key=lambda z: (len(z), z)):
    print(f"{g:4s}{groups[g]:4d}" + "".join(f"{m([x for x in r['systems'][n] if st[x['id']]['needs'] == g], 'answer'):>9s} ({m([x for x in r['systems'][n] if st[x['id']]['needs'] == g], 'trace')[1:]})" for n in names))
a, b = r["systems"]["A+B+C"], r["systems"]["C+B+A (order)"]
print("\nmerge order: identical answers and operations in", sum(x["got"] == y["got"] and x["ops"] == y["ops"] for x, y in zip(a, b)), "of", len(a))
for n in ("A+B+C", "joint", "A+B+C no exchange"):
    amb = collections.Counter()
    for x in r["systems"][n]:
        amb.update(x["amb"])
    print(n, "sentences reached in the right state with more than one executable reading:", dict(amb))
gold = collections.Counter(); right = collections.Counter()
for x in a:
    for g, o in zip(st[x["id"]]["ops"], x["ops"]):
        gold[g] += 1; right[g] += g == o
print("A+B+C operation recognised, by gold operation:", {k: f"{right[k]}/{gold[k]}" for k in gold})
conf = collections.Counter((g, o) for x in a for g, o in zip(st[x["id"]]["ops"], x["ops"]) if g != o)
print("confusions (gold, chosen):", conf.most_common(12))
