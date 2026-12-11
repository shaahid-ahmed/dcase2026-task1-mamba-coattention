import sys,json,csv,random,numpy as np,torch
sys.path.insert(0,"/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/kucukoglu/scripts")
from models import BaseClassifier
K="/Users/shaah/Documents/Fall2026/Machine Lsitening/Project/bst-replication/external/kucukoglu/model_outputs/model_output"
B="/Users/shaah/bst-kaggle/upload/bst-data"; OUT="/private/tmp/wsp_blind/pkg"; S="/private/tmp/claude-501/-Users-shaah-Documents-Fall2026-Machine-Lsitening-Project/8381d917-1e37-41d1-92b5-bc4b621fc650/scratchpad"
CLASSES=["m-sp","m-si","m-m","is-p","is-s","is-w","is-k","is-e","sp-s","sp-c","sp-p","fx-o","fx-v","fx-m","fx-h","fx-a","fx-n","fx-ex","fx-el","ss-n","ss-i","ss-u","ss-s"]
rows={}
for l in open(B+"/processed_metadata/20260610_234726_BSD10k_gpt-5.4-mini_2ffa7194/predictions.jsonl"):
    d=json.loads(l); rows[d["sound_id"]]=d
sp=list(csv.DictReader(open(K+"/both/fold_0/splits.csv")))
test=[int(r['index']) for r in sp if r['split']=='test']
random.seed(1); pick=random.sample(test,700)
A=[];T=[];caps=[];y=[]
for i in pick:
    r=rows[i]; sid=i
    A.append(np.load(f"{B}/BSD10k-v1.2/features/clap_audio_embeddings/{sid}.npy")); T.append(np.load(f"{B}/BSD10k-v1.2/features/clap_text_embeddings/{sid}.npy"))
    caps.append(r['raw_response'].replace("\n"," ")); y.append(CLASSES.index(r['target_class']))
A=np.stack(A).astype('float32');T=np.stack(T).astype('float32');y=np.array(y)
# validate order: run model_1 on probe
sd=torch.load(K+"/both/fold_0/best_model.pth",map_location="cpu",weights_only=False); cfg=sd['config']
m=BaseClassifier(hidden_size=cfg['hidden_size'],num_classes=23,emb_size_audio=512,emb_size_text=512,dropout=cfg['dropout'],use_batch_norm=True,mode="both"); m.load_state_dict(sd['model_state']); m.eval()
with torch.no_grad(): _,lg,_,att=m(torch.tensor(A),torch.tensor(T))
print("acc both",(lg.argmax(1).numpy()==y).mean(),"gate mean",att.mean(0))
np.savez(OUT+"/probe_inputs.npz",x_A=A,x_B=T)
open(OUT+"/probe_notes.txt","w").write("\n".join(f"{i}\t{c}" for i,c in enumerate(caps)))
np.save(S+"/probe_labels_PRIVATE.npy",y)
