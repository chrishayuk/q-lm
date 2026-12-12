import json, struct, os, numpy as np, sys
CK=sys.argv[1]
def st(path, T):
    h={}; o=0; bl=[]
    for k,a in T.items():
        b=a.tobytes(); h[k]={"dtype":{"<f8":"F64","<f4":"F32"}[a.dtype.str],"shape":list(a.shape),"data_offsets":[o,o+len(b)]}; o+=len(b); bl.append(b)
    j=json.dumps(h).encode(); open(path,"wb").write(struct.pack("<Q",len(j))+j+b"".join(bl))
man=json.load(open(f"{CK}/manifest.json"))
A={k:np.ascontiguousarray(np.load(f"{CK}/{m['file']}")) for k,m in man["arrays"].items()}
os.makedirs("fr_hf",exist_ok=True); st("fr_hf/model.safetensors",A)
json.dump({"architectures":["QLMForCausalLM"],"model_type":"qlm","hidden_size":64,"vocab_size":8527,"qlm":man["config"]},open("fr_hf/config.json","w"))
H,V=16,32; r=np.random.default_rng(0)
def llama(dt):
    g=lambda *s:(r.normal(size=s)*.1).astype(dt); p="model.layers.0."
    return {"model.embed_tokens.weight":g(V,H),**{p+f"self_attn.{n}_proj.weight":g(H,H) for n in "qkvo"},p+"mlp.gate_proj.weight":g(32,H),p+"mlp.up_proj.weight":g(32,H),
     p+"mlp.down_proj.weight":g(H,32),p+"input_layernorm.weight":g(H),p+"post_attention_layernorm.weight":g(H),"model.norm.weight":g(H),"lm_head.weight":g(V,H)}
for n,dt in(("ll32",np.float32),("ll64",np.float64)):
    os.makedirs(n,exist_ok=True); st(n+"/model.safetensors",llama(dt))
    json.dump({"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":H,"vocab_size":V,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":32,"hidden_act":"silu","rms_norm_eps":1e-5,"rope_theta":10000.0,"max_position_embeddings":64,"tie_word_embeddings":False,"attention_bias":False,"mlp_bias":False,"torch_dtype":"float32" if n=="ll32" else "float64"},open(n+"/config.json","w"))
