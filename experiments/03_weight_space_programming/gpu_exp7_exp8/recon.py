import sys, json, glob, torch
from types import SimpleNamespace
sys.path.insert(0,"/scratch/<netid>/bst-replication/external/cpjku/src")
from dcase2026_task1.experiments import training as T
run=sorted(glob.glob("/scratch/<netid>/bst-replication/results/cpjku_runs/20261207_170907_BSD10k_lclap_*"))[0]
cfg=json.load(open(run+"/config.json"))
args=SimpleNamespace(embedding_model="lclap",checkpoint_dir=cfg["checkpoint_dir"],trust_checkpoint=True,use_llm_prior_embedding_fusion=False)
sr=T.resolve_embedding_sample_rate("lclap")
m=T.build_embedding_model(args,sample_rate=sr)
print("type",type(m).__name__,"sr",sr,"out_dim",m.output_dim)
ck=torch.load(glob.glob(run+"/checkpoints/*.ckpt")[0],map_location="cpu",weights_only=False)
ks=list(ck["state_dict"].keys()); print(len(ks),ks[:3],ks[-3:])
n=0
for name,mod in m.named_modules():
    if type(mod).__name__=="WindowAttention":
        n+=1
        if n<=3 or n%6==0: print(name,"heads",mod.num_heads,"dim",mod.dim,"proj",tuple(mod.proj.weight.shape))
print("WindowAttention modules",n)
print("heads per module", sorted({mod.num_heads for _,mod in m.named_modules() if type(mod).__name__=="WindowAttention"}))
print("total params",sum(p.numel() for p in m.parameters()))
