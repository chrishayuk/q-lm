"""The kernels of E2, by definition content id. The right-hand side is a claim, judged by tests/kernels.rs and gate G5. usage: lowerings.py NATIVE_DIR"""
import hashlib, json, sys
import programs as P
D = {"address": P.address([1, 3, 7], False), "address_by_query": P.address([1, 3, 7], True), "route_softmax": P.softmax_route(), "route_damped": P.damped_route(4), "weighted_read": P.WEIGHTED_READ, "hmm_filter": P.HMM_FILTER,
     "project": P.PROJECT, "nearest_memory": P.nearest_memory(4), "readout": P.READOUT, "log_softmax": P.LOG_SOFTMAX, "find_rows": P.FIND_ROWS, "predict_fr": P.fr(8525, 257)["definitions"]["predict"], "predict_f3": P.f3(8525, 4, 4)["definitions"]["predict"]}
K = {"find_rows": "find_in_sorted_keys", "route_damped": "route_positive_top4_damped", "nearest_memory": "nearest_memory4", "predict_fr": "interpret", "predict_f3": "interpret"}
idof = lambda d: hashlib.sha256(json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
json.dump({idof(d): K.get(n, n) for n, d in D.items()}, open(f"{sys.argv[1]}/lowerings.json", "w"), indent=1, sort_keys=True); json.dump(D, open(f"{sys.argv[1]}/tests/definitions.json", "w"), indent=1)
