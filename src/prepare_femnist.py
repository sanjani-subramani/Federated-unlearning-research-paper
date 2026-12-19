"""FEMNIST (flwrlabs/femnist): natural partition by writer_id. Seed 42."""
import json, hashlib, numpy as np, pandas as pd
from datasets import load_dataset
SEED=42; N_CLIENTS=100; MIN_SAMPLES=100
ds=load_dataset("flwrlabs/femnist", split="train", cache_dir="data/raw/hf_cache")
print(ds)
meta=ds.remove_columns([c for c in ds.column_names if c=="image"])
df=meta.to_pandas()
print(df.columns.tolist(), len(df))
cnt=df.groupby("writer_id").size()
labcol="character" if "character" in df.columns else "label"
stats={"n_samples":int(len(df)),"n_writers":int(cnt.size),"n_classes":int(df[labcol].nunique()),
 "label_column":labcol,"samples_per_writer":{"mean":float(cnt.mean()),"std":float(cnt.std(ddof=0)),"min":int(cnt.min()),"max":int(cnt.max()),"median":float(cnt.median())},
 "writers_with_>=%d"%MIN_SAMPLES:int((cnt>=MIN_SAMPLES).sum())}
elig=sorted(cnt[cnt>=MIN_SAMPLES].index.tolist())
rng=np.random.RandomState(SEED)
chosen=sorted(rng.choice(elig,size=N_CLIENTS,replace=False).tolist()) if len(elig)>=N_CLIENTS else None
if chosen is None: stats["error"]="fewer eligible writers than requested"
else:
    sub=cnt.loc[chosen]
    stats["subset"]={"n_writers":len(chosen),"total_samples":int(sub.sum()),"mean":float(sub.mean()),"std":float(sub.std(ddof=0)),"min":int(sub.min()),"max":int(sub.max())}
    # per-writer row indices into the HF dataset (train split order)
    idx={str(w):np.where(df.writer_id.values==w)[0].tolist() for w in chosen}
    json.dump({"seed":SEED,"min_samples":MIN_SAMPLES,"source":"flwrlabs/femnist train","writer_ids":chosen,"row_indices":idx},open("data/splits/femnist_clients.json","w"))
    cc=pd.DataFrame({w:df.iloc[idx[str(w)]][labcol].value_counts().sort_index() for w in chosen}).fillna(0).astype(int)
    cc.T.to_csv("results/phase1/femnist_client_label_counts.csv")
    pd.DataFrame({"writer_id":chosen,"n":sub.values}).to_csv("results/phase1/femnist_client_counts.csv",index=False)
json.dump(stats,open("results/phase1/femnist_stats.json","w"),indent=2)
print(json.dumps(stats,indent=2))
