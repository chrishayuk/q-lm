"""E4: GPT-2 and Mamba2 in the same vocabulary. Descriptions only: shapes but no weights, never executed. usage: describe.py OUT_DIR
Semantics read from larql c964e417b (layer.rs, exec/mamba2.rs) and the public GPT-2 layout. The sizes are illustrative."""
import json, os, sys
from programs import s, call, const, define
NUM = {**{k: "f32" for k in "storage decode compute accumulate state output".split()}, "order": "ascending", "authority": "none: a description, not a qualified model", "tolerance": "0"}
def manifest(name, vocab, ops, prog):
    return {"format": "qlm-portable-experiment/0", "notice": "Experimental research artifact. Not a VINDEX3 container.", "source": {"description": name}, "numerics": NUM,
            "vocabulary": {"payload": "description only", "size": vocab, "unit": "subword"}, "operands": {k: {"dtype": "f32", "shape": v, "payload": "description only"} for k, v in ops.items()}, "carried": {}, "program": prog}
F = lambda out, v: const(out, v, "f32")
AFFINE = define("x w b", [s("y", "contract", "x", "w", spec="i,ij->j"), s("z", "add", "y", "b")], "z")
SOFTMAX = define("v", [s("top", "reduce", "v", func="max", keep=True), s("d", "sub", "v", "top"), s("e", "map", "d", func="exp"), s("z", "reduce", "e", func="sum", keep=True), s("w", "div", "e", "z")], "w")

def gpt2(V=50257, D=768, L=12, H=12, C=1024):
    hd = D // H
    norm = define("x g b", [F("n", D), F("eps", "1e-5"), s("t", "reduce", "x", func="sum", keep=True), s("mean", "div", "t", "n"), s("c", "sub", "x", "mean"), s("q", "map", "c", func="square"), s("qs", "reduce", "q", func="sum", keep=True),
        s("var", "div", "qs", "n"), s("ve", "add", "var", "eps"), s("sd", "map", "ve", func="sqrt"), s("u", "div", "c", "sd"), s("ug", "mul", "u", "g"), s("y", "add", "ug", "b")], "y")
    attend = define("q keys values", [s("raw", "contract", "keys", "q", spec="nhd,hd->hn"), F("width", hd), s("root", "map", "width", func="sqrt"), s("scores", "div", "raw", "root"), call("w", "softmax", "scores"), s("o", "contract", "w", "values", spec="hn,nhd->hd"), s("out", "reshape", "o", shape=[D])], "out")
    gelu = define("x", [F("half", "0.5"), F("one", "1.0"), F("k", "0.044715"), F("r", "0.7978845608028654"), s("x2", "mul", "x", "x"), s("x3", "mul", "x2", "x"), s("kx", "mul", "x3", "k"), s("a", "add", "x", "kx"), s("ra", "mul", "a", "r"), s("t", "map", "ra", func="tanh"), s("t1", "add", "t", "one"), s("hx", "mul", "x", "half"), s("y", "mul", "hx", "t1")], "y")
    ops = {"wte": [V, D], "wpe": [C, D], "ln_f.g": [D], "ln_f.b": [D]}; reg = {}; b = [const("key", 0, "i64"), const("value", 1, "i64"), s("e", "take", "@wte", "token", axis=0), s("seen", "read", region="position"), s("at", "length", "seen"), s("pe", "take", "@wpe", "at", axis=0), s("h0", "add", "e", "pe"), s("", "append", "token", region="position")]
    reg["position"] = {"dtype": "i64", "shape": [], "growth": "append", "limit": C, "init": "empty", "reset": "sequence"}
    for l in range(L):
        n = f"h.{l}."; ops |= {n + "ln_1.g": [D], n + "ln_1.b": [D], n + "c_attn.w": [D, 3 * D], n + "c_attn.b": [3 * D], n + "c_proj.w": [D, D], n + "c_proj.b": [D], n + "ln_2.g": [D], n + "ln_2.b": [D], n + "mlp.c_fc.w": [D, 4 * D], n + "mlp.c_fc.b": [4 * D], n + "mlp.c_proj.w": [4 * D, D], n + "mlp.c_proj.b": [D]}
        # one region: a key and its value are one row, so their lengths cannot differ (two regions were refused by admission)
        reg[f"kv{l}"] = {"dtype": "f32", "shape": [2, H, hd], "growth": "append", "init": "empty", "reset": "sequence"}
        b += [call(f"a{l}", "norm", f"h{l}", f"@{n}ln_1.g", f"@{n}ln_1.b", label=f"ln_1.{l}"), call(f"qkv{l}", "affine", f"a{l}", f"@{n}c_attn.w", f"@{n}c_attn.b", label=f"c_attn.{l}")]
        for i, r in enumerate("qkv"): b += [s(f"{r}_{l}", "slice", f"qkv{l}", axis=0, **{"from": i * D, "to": (i + 1) * D}), s(f"{r}h{l}", "reshape", f"{r}_{l}", shape=[H, hd] if r == "q" else [1, H, hd])]
        b += [s(f"row{l}", "concat", f"kh{l}", f"vh{l}"), s("", "append", f"row{l}", region=f"kv{l}"), s(f"kv{l}", "read", region=f"kv{l}"), s(f"ks{l}", "take", f"kv{l}", "key", axis=1), s(f"vs{l}", "take", f"kv{l}", "value", axis=1), call(f"o{l}", "attend", f"qh{l}", f"ks{l}", f"vs{l}", label=f"attend.{l}"),
              call(f"p{l}", "affine", f"o{l}", f"@{n}c_proj.w", f"@{n}c_proj.b", label=f"c_proj.{l}"), s(f"m{l}", "add", f"h{l}", f"p{l}"), call(f"n{l}", "norm", f"m{l}", f"@{n}ln_2.g", f"@{n}ln_2.b", label=f"ln_2.{l}"),
              call(f"f{l}", "affine", f"n{l}", f"@{n}mlp.c_fc.w", f"@{n}mlp.c_fc.b", label=f"c_fc.{l}"), call(f"g{l}", "gelu", f"f{l}", label=f"gelu.{l}"), call(f"d{l}", "affine", f"g{l}", f"@{n}mlp.c_proj.w", f"@{n}mlp.c_proj.b", label=f"mlp_proj.{l}"), s(f"h{l+1}", "add", f"m{l}", f"d{l}")]
    b += [call("x", "norm", f"h{L}", "@ln_f.g", "@ln_f.b", label="ln_f"), s("logits", "contract", "@wte", "x", spec="vi,i->v")]
    return manifest("GPT-2 small: learned positions, pre-norm, GELU MLP, tied head", V, ops, {"regions": reg, "definitions": {"norm": norm, "affine": AFFINE, "softmax": SOFTMAX, "attend": attend, "gelu": gelu},
        "entries": {"step": {"input": {"name": "token", "below": V}, "body": b, "returns": ["logits"]}}, "observe": {"x": "x", "logits": "logits"}})

def mamba2(V=50288, D=768, L=24, HD=64, S=128, K=4):
    I = 2 * D; H = I // HD; CD = I + 2 * S
    def rmsnorm(width): return define("x w", [F("n", width), F("eps", "1e-5"), s("q", "map", "x", func="square"), s("t", "reduce", "q", func="sum", keep=True), s("var", "div", "t", "n"), s("ve", "add", "var", "eps"), s("sd", "map", "ve", func="sqrt"), s("u", "div", "x", "sd"), s("y", "mul", "u", "w")], "y")
    silu = define("x", [F("one", "1.0"), s("m", "map", "x", func="neg"), s("e", "map", "m", func="exp"), s("d", "add", "one", "e"), s("y", "div", "x", "d")], "y")
    cut = lambda o, x, a, z: s(o, "slice", x, axis=0, **{"from": a, "to": z})
    mixer = define("x window ssm in_proj conv conv_bias a_log d dt_bias norm out_proj", [
        s("mixed", "contract", "x", "in_proj", spec="i,ji->j"), cut("z", "mixed", 0, I), cut("xbc", "mixed", I, I + CD), cut("dt_raw", "mixed", I + CD, I + CD + H),
        cut("recent", "window", 1, K), s("row", "reshape", "xbc", shape=[1, CD]), s("window_next", "concat", "recent", "row"), s("cv", "contract", "window_next", "conv", spec="kc,ck->c"), s("cb", "add", "cv", "conv_bias"), call("c", "silu", "cb", label="silu_conv"),
        cut("u_", "c", 0, I), s("u", "reshape", "u_", shape=[H, HD]), cut("bv", "c", I, I + S), cut("cvv", "c", I + S, CD),
        s("dts", "add", "dt_raw", "dt_bias"), s("dt0", "map", "dts", func="softplus"), F("floor", "0.0"), s("dt", "max", "dt0", "floor"),
        s("ae", "map", "a_log", func="exp"), s("a", "map", "ae", func="neg"), s("da", "mul", "dt", "a"), s("decay", "map", "da", func="exp"), s("kept", "contract", "decay", "ssm", spec="h,hds->hds"),
        s("du", "contract", "dt", "u", spec="h,hd->hd"), s("write", "contract", "du", "bv", spec="hd,s->hds"), s("ssm_next", "add", "kept", "write"),
        s("y0", "contract", "ssm_next", "cvv", spec="hds,s->hd"), s("skip", "contract", "d", "u", spec="h,hd->hd"), s("y1", "add", "y0", "skip"), s("y2", "reshape", "y1", shape=[I]), call("gate", "silu", "z", label="silu_gate"), s("g", "mul", "y2", "gate"), call("n", "rms_inner", "g", "norm"),
        s("out", "contract", "n", "out_proj", spec="i,ji->j")], "out window_next ssm_next")
    ops = {"embedding": [V, D], "norm_f": [D]}; reg = {}; b = [s("h0", "take", "@embedding", "token", axis=0)]
    for l in range(L):
        n = f"layers.{l}."; shp = {"in_proj": [2 * I + 2 * S + H, D], "conv1d": [CD, K], "conv1d_bias": [CD], "a_log": [H], "d": [H], "dt_bias": [H], "mixer_norm": [I], "out_proj": [D, I]}
        ops |= {n + "norm": [D], **{n + k: v for k, v in shp.items()}}
        reg |= {f"window{l}": {"dtype": "f32", "shape": [K, CD], "growth": "fixed", "init": "zeros", "reset": "sequence"}, f"ssm{l}": {"dtype": "f32", "shape": [H, HD, S], "growth": "fixed", "init": "zeros", "reset": "sequence"}}
        b += [call(f"x{l}", "rms_outer", f"h{l}", f"@{n}norm", label=f"norm.{l}"), s(f"w{l}", "read", region=f"window{l}"), s(f"s{l}", "read", region=f"ssm{l}"), call(f"o{l} wn{l} sn{l}", "mixer", f"x{l}", f"w{l}", f"s{l}", *[f"@{n}{k}" for k in shp], label=f"mixer.{l}"),
              s("", "write", f"wn{l}", region=f"window{l}"), s("", "write", f"sn{l}", region=f"ssm{l}"), s(f"h{l+1}", "add", f"h{l}", f"o{l}")]
    b += [call("x", "rms_outer", f"h{L}", "@norm_f", label="norm_f"), s("logits", "contract", "@embedding", "x", spec="vi,i->v")]
    return manifest("Mamba2 (one group): depthwise convolution window, state-space recurrence, gated RMS norm, tied head", V, ops, {"regions": reg, "definitions": {"rms_inner": rmsnorm(I), "rms_outer": rmsnorm(D), "silu": silu, "mixer": mixer},
        "entries": {"step": {"input": {"name": "token", "below": V}, "body": b, "returns": ["logits"]}}, "observe": {"x": "x", "logits": "logits"}})

if __name__ == "__main__":
    os.makedirs(sys.argv[1], exist_ok=True)
    for n, m in (("gpt2", gpt2()), ("mamba2", mamba2())): json.dump(m, open(f"{sys.argv[1]}/{n}.json", "w"), indent=1); print(n, len(m["operands"]), "operands", len(m["program"]["regions"]), "regions")
