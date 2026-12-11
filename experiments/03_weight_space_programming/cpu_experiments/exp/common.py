import sys,json,csv,os,numpy as np,torch
sys.path.insert(0,"/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/kucukoglu/scripts")
from models import BaseClassifier
K="/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/kucukoglu/model_outputs/model_output"
B="/Users/shaah/bst-kaggle/upload/bst-data"; S="/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad"
CLASSES=["m-sp","m-si","m-m","is-p","is-s","is-w","is-k","is-e","sp-s","sp-c","sp-p","fx-o","fx-v","fx-m","fx-h","fx-a","fx-n","fx-ex","fx-el","ss-n","ss-i","ss-u","ss-s"]
def data():
    c=S+"/exp/cache.npz"
    if os.path.exists(c): d=np.load(c); return d['ids'],d['A'],d['T'],d['y']
    lab={}
    for l in open(B+"/processed_metadata/20260610_234726_BSD10k_gpt-5.4-mini_2ffa7194/predictions.jsonl"):
        d=json.loads(l); lab[d['sound_id']]=CLASSES.index(d['target_class'])
    ids=np.array(sorted(lab)); A=np.stack([np.load(f"{B}/BSD10k-v1.2/features/clap_audio_embeddings/{i}.npy") for i in ids]).astype('float32')
    T=np.stack([np.load(f"{B}/BSD10k-v1.2/features/clap_text_embeddings/{i}.npy") for i in ids]).astype('float32')
    y=np.array([lab[i] for i in ids]); np.savez(c,ids=ids,A=A,T=T,y=y); return ids,A,T,y
def load(fold,mode="both",root=K):
    sd=torch.load(f"{root}/{mode}/fold_{fold}/best_model.pth",map_location="cpu",weights_only=False);c=sd['config']
    m=BaseClassifier(hidden_size=c['hidden_size'],num_classes=23,emb_size_audio=512,emb_size_text=512 if mode=="both" else 0,dropout=c['dropout'],use_batch_norm=True,mode=mode)
    m.load_state_dict(sd['model_state']);m.eval();return m
def test_idx(fold,ids,root=K):
    sp={int(r['index']):r['split'] for r in csv.DictReader(open(f"{root}/both/fold_{fold}/splits.csv"))}
    return np.array([i for i,s in enumerate(ids) if sp.get(int(s))=='test'])

def split_idx(fold,ids,which,root=K):
    sp={int(r['index']):r['split'] for r in csv.DictReader(open(f"{root}/both/fold_{fold}/splits.csv"))}
    return np.array([i for i,s in enumerate(ids) if sp.get(int(s))==which])
def fwd(m,a,t,wa=None):
    """full forward with optional per-sample audio gate weight wa (tensor [N]) overriding the learned gate"""
    fa=m.audio_emb_extractor(a); ft=m.text_emb_extractor(t)
    if wa is None: fused,_=m.fusion(fa,ft)
    else: w=wa[:,None]; fused=w*fa+(1-w)*ft
    z=m.latent_projector(fused)
    for b in m.residual_classifier: z=b(z)
    return m.class_predictor(z),fa,ft
