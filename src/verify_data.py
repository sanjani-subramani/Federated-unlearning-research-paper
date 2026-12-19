"""Phase 1 verification: per-client counts, label histograms, image grids, checksums. Seed 42."""
import json, glob, hashlib, os, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from datasets import load_dataset
R="results/phase1/"; F="figures/phase1/"; os.makedirs(F,exist_ok=True)
rng=np.random.RandomState(42)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()
def grid(ds,idx,labels,path,title,cols=10,gray=False):
    fig,ax=plt.subplots(len(idx)//cols,cols,figsize=(cols*1.1,len(idx)//cols*1.3))
    for a,i in zip(ax.ravel(),idx):
        a.imshow(ds[int(i)]["img" if "img" in ds.column_names else "image"],cmap="gray" if gray else None); a.set_title(str(labels[int(i)]),fontsize=7); a.axis("off")
    fig.suptitle(title,fontsize=9); fig.tight_layout(); fig.savefig(path,dpi=120); plt.close(fig)
# ---- FEMNIST
fe=json.load(open("data/splits/femnist_clients.json"))
ds=load_dataset("flwrlabs/femnist",split="train",cache_dir="data/raw/hf_cache")
chars=np.array(ds["character"]); wid=np.array(ds["writer_id"])
cls=sorted(set(chars.tolist()))
M=np.array([[np.sum(chars[fe["row_indices"][str(w)]]==c) for c in cls] for w in fe["writer_ids"]])
pd.DataFrame(M,index=fe["writer_ids"],columns=cls).to_csv(R+"femnist_label_hist.csv")
fig,ax=plt.subplots(figsize=(11,5)); im=ax.imshow(M,aspect="auto"); ax.set_xlabel("class (62)"); ax.set_ylabel("client (writer, 100)"); ax.set_title("FEMNIST: per-client label counts (natural split, 100 writers)"); fig.colorbar(im); fig.tight_layout(); fig.savefig(F+"femnist_label_hist.png",dpi=130); plt.close(fig)
sel=rng.choice(fe["row_indices"][str(fe["writer_ids"][0])],20,replace=False)
grid(ds,sel,chars,F+"femnist_grid.png",f"FEMNIST writer {fe['writer_ids'][0]} (label above image)",gray=True)
assert all(np.all(wid[fe["row_indices"][str(w)]]==w) for w in fe["writer_ids"]); print("femnist writer indices consistent")
# ---- Dirichlet
summ={}
for name,repo in [("cifar10","uoft-cs/cifar10"),("fmnist","zalando-datasets/fashion_mnist")]:
    d=load_dataset(repo,split="train",cache_dir="data/raw/hf_cache"); lab=np.array(d["label"])
    fig,axs=plt.subplots(1,3,figsize=(15,4))
    for ax,a in zip(axs,[0.01,0.1,0.5]):
        s=json.load(open(f"data/splits/{name}_dirichlet_alpha{a}.json"))["client_indices"]
        allidx=sorted(i for p in s for i in p); assert allidx==list(range(len(lab))), "split is not a partition"
        H=np.array([np.bincount(lab[p],minlength=10) for p in s])
        pd.DataFrame(H,columns=range(10)).to_csv(R+f"{name}_alpha{a}_label_hist.csv",index_label="client")
        bottom=np.zeros(10)
        for c in range(10): ax.bar(range(10),H[:,c],bottom=bottom,label=str(c)); bottom+=H[:,c]
        ax.set_title(f"{name} alpha={a}"); ax.set_xlabel("client"); ax.set_ylabel("samples")
        summ[f"{name}_alpha{a}"]={"client_sizes":H.sum(1).tolist(),"partition_ok":True}
    axs[0].legend(title="class",fontsize=6,ncol=2); fig.tight_layout(); fig.savefig(F+f"{name}_label_hist.png",dpi=130); plt.close(fig)
    grid(d,rng.choice(len(lab),20,replace=False),lab,F+f"{name}_grid.png",f"{name} random train samples (class id above)",gray=(name=="fmnist"))
json.dump(summ,open(R+"dirichlet_verification.json","w"),indent=2)
# ---- checksums
ck={"splits":{p.replace("\\","/"):sha(p) for p in sorted(glob.glob("data/splits/*.json"))}}
raw={}
for p in sorted(glob.glob("data/raw/hf_cache/**/*.parquet",recursive=True))+sorted(glob.glob("data/raw/hf_cache/**/*.arrow",recursive=True)):
    raw[p.replace("\\","/")]={"bytes":os.path.getsize(p),"sha256":sha(p)}
ck["raw_files"]=raw
json.dump(ck,open(R+"checksums.json","w"),indent=2); print(json.dumps({k:len(v) for k,v in ck.items()}))
