import torch, numpy as np, json, sys, random
out=sys.argv[1]; root="/Users/shaah/bst-kaggle/k1-output/bst/external/kucukoglu/model_outputs/model_output"
def load(m): return torch.load(f"{root}/{m}/fold_0/best_model.pth",map_location="cpu",weights_only=False)['model_state']
def anon(sd,name):
    d={}; 
    for i,(k,v) in enumerate(sd.items()):
        d[f"p{i:03d}"]=v.numpy() if v.dim()>0 else np.array(v.item())
    np.savez(f"{out}/{name}.npz",**d)
both=load("both"); aud=load("audio")
print({k:int(v) for k,v in both.items() if 'num_batches' in k and 'audio_emb_extractor.input_norm' in k})
torch.manual_seed(0)
rnd={}
for k,v in both.items():
    if v.dim()>=2: w=torch.empty_like(v); torch.nn.init.kaiming_uniform_(w,a=5**.5); rnd[k]=w
    elif 'running_var' in k: rnd[k]=torch.ones_like(v)
    elif 'running_mean' in k or k.endswith('bias'): rnd[k]=torch.zeros_like(v)
    elif k.endswith('norm.weight') or 'norm' in k and k.endswith('weight'): rnd[k]=torch.ones_like(v)
    elif 'num_batches' in k: rnd[k]=torch.zeros_like(v)
    else: rnd[k]=v.clone()
anon(both,"model_1"); anon(aud,"model_2"); anon(rnd,"model_3")
