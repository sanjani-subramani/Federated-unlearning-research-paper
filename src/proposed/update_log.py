"""Per-round log of client updates used by the defense (statistics) and the verifier (hashes, commitments).

Compact statistics are always kept in memory. Full update tensors are kept in memory, or on disk when `path`
is given (needed at full scale), or not at all (`store_full=False`).
"""
import hashlib, os
import numpy as np
import torch


def flat(diff):
    return torch.cat([v.reshape(-1).float() for _, v in sorted(diff.items())]) if diff else torch.zeros(0)


def tensor_digest(vec):
    return hashlib.sha256(vec.detach().cpu().contiguous().numpy().astype(np.float32).tobytes()).hexdigest()


def state_hash(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(state[k].detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class UpdateLog:
    def __init__(self, path=None, store_full=True, scheme=None):
        self.path, self.store_full, self.scheme = path, store_full, scheme
        self.rounds = []          # list of dicts with statistics, hashes, commitments
        self._mem = {}
        if path:
            os.makedirs(path, exist_ok=True)

    def add_round(self, t, updates, weights, global_model):
        vecs = {c: flat(d) for c, d in updates.items()}
        ids = sorted(vecs)
        stack = torch.stack([vecs[c] for c in ids])
        total = stack.sum(0)
        rec = {"round": t, "selected": ids, "weights": {c: int(weights[c]) for c in ids}, "norm": {}, "l1": {},
               "cos_mean": {}, "digest": {}}
        for i, c in enumerate(ids):
            ref = (total - stack[i]) / (len(ids) - 1) if len(ids) >= 3 else total / len(ids)   # leave-one-out mean
            rec["norm"][c] = float(stack[i].norm()); rec["l1"][c] = float(stack[i].abs().sum())
            rec["cos_mean"][c] = float(torch.nn.functional.cosine_similarity(stack[i], ref, dim=0)) if ref.norm() > 0 else 0.0
            rec["digest"][c] = tensor_digest(stack[i])
        rec["param_hash"] = state_hash(global_model.state_dict())
        if self.scheme is not None:
            rec["commit"] = {c: self.scheme.commit_update(vecs[c], c, t) for c in ids}
        self.rounds.append(rec)
        if self.store_full:
            if self.path:
                torch.save(updates, os.path.join(self.path, f"round_{t}.pt"))
            else:
                self._mem[t] = {c: {k: v.detach().cpu().clone() for k, v in d.items()} for c, d in updates.items()}

    def get_updates(self, t):
        if t in self._mem:
            return self._mem[t]
        return torch.load(os.path.join(self.path, f"round_{t}.pt"), map_location="cpu")

    def as_round_records(self):
        """Format used by the attacks / FedEraser: [{'selected', 'updates', 'weights'}]."""
        return [{"selected": r["selected"], "updates": self.get_updates(r["round"]), "weights": r["weights"]} for r in self.rounds]
