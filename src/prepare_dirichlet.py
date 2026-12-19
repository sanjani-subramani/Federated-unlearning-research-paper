"""CIFAR-10 / Fashion-MNIST Dirichlet label-skew splits (10 clients). Seed 42. Train sets only."""
import json, numpy as np
from datasets import load_dataset
SEED=42; K=10; ALPHAS=[0.01,0.1,0.5]; MIN_SIZE=10; MAX_TRIES=100000
def split(labels, alpha, seed):
    rng=np.random.RandomState(seed); n_cls=int(labels.max())+1; tries=0
    while True:
        tries+=1
        parts=[[] for _ in range(K)]
        for c in range(n_cls):
            idx=np.where(labels==c)[0]; rng.shuffle(idx)
            p=rng.dirichlet(np.repeat(alpha,K))
            cuts=(np.cumsum(p)*len(idx)).astype(int)[:-1]
            for k,part in enumerate(np.split(idx,cuts)): parts[k]+=part.tolist()
        if min(len(p) for p in parts)>=MIN_SIZE: return [sorted(p) for p in parts], tries
        if tries>=MAX_TRIES: return None, tries
out={}
# torchvision's CIFAR-10 host (cs.toronto.edu) had an expired TLS cert on 2026-12-19, so the Hugging Face mirrors are used.
for name,repo,labcol in [("cifar10","uoft-cs/cifar10","label"),("fmnist","zalando-datasets/fashion_mnist","label")]:
    ds=load_dataset(repo,split="train",cache_dir="data/raw/hf_cache")
    labels=np.array(ds[labcol])
    for a in ALPHAS:
        parts,tries=split(labels,a,SEED)
        if parts is None: out[f"{name}_alpha{a}"]={"error":f"no split with min client size {MIN_SIZE} in {MAX_TRIES} tries"}; continue
        json.dump({"dataset":name,"alpha":a,"n_clients":K,"seed":SEED,"min_size_constraint":MIN_SIZE,"resample_tries":tries,"client_indices":parts},open(f"data/splits/{name}_dirichlet_alpha{a}.json","w"))
        out[f"{name}_alpha{a}"]={"tries":tries,"client_sizes":[len(p) for p in parts],"total":sum(len(p) for p in parts),"n_train":len(labels)}
        print(name,a,out[f"{name}_alpha{a}"])
json.dump(out,open("results/phase1/dirichlet_summary.json","w"),indent=2)
