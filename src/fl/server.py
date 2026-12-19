import copy, os
import numpy as np
import torch
from .client import evaluate
from .utils import apply_model_diff


class Server:
    def __init__(self, model, clients, test_loader, frac, local_epochs, lr, batch_size, seed=42):
        self.model, self.clients, self.test_loader = model, clients, test_loader
        self.frac, self.epochs, self.lr, self.bs, self.seed = frac, local_epochs, lr, batch_size, seed
        self.last_updates = {}  # client id -> diff of the latest round

    def select_clients(self, fraction, seed):
        """Deterministic subset (sorted by position) of size max(1, round(fraction*K))."""
        k = max(1, int(round(fraction * len(self.clients))))
        idx = np.random.RandomState(seed).choice(len(self.clients), k, replace=False)
        return sorted(idx.tolist())

    def aggregate(self, updates, weights):
        """FedAvg: sample-count weighted mean of the clients' diffs, applied to the global model."""
        w = np.array(weights, dtype=np.float64); w = w / w.sum()
        avg = {k: sum(float(wi) * u[k] for wi, u in zip(w, updates)) for k in updates[0]}
        self.model.load_state_dict(apply_model_diff(self.model, avg))
        return avg

    def _client_round(self, client, round_num):
        return client.local_train(self.model, self.epochs, self.lr, self.bs, seed=self.seed + 1000 * round_num + client.id)

    def global_eval(self, test_loader=None):
        return evaluate(self.model, test_loader or self.test_loader)

    def per_client_acc(self):
        return {c.id: c.local_eval(self.model)[0] for c in self.clients}

    def train_one_round(self, round_num):
        sel = self.select_clients(self.frac, self.seed + round_num)
        results = [self._client_round(self.clients[i], round_num) for i in sel]
        avg = self.aggregate([r[0] for r in results], [r[2] for r in results])
        self.last_updates = {self.clients[i].id: r[0] for i, r in zip(sel, results)}
        self.last_avg_update = avg
        acc, loss = self.global_eval()
        return {"round": round_num, "selected": [self.clients[i].id for i in sel],
                "train_loss": float(np.average([r[1] for r in results], weights=[r[2] for r in results])),
                "global_acc": acc, "global_loss": loss}

    def save(self, path, extra=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({"model": self.model.state_dict(), "extra": extra}, path)

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(ck["model"]); return ck.get("extra")
