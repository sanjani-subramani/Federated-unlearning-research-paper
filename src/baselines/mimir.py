"""Mimir personalized FL (own implementation following the paper's description; see docs/MIMIR_SPECS.md).

Shared and averaged by the server: backbone (theta, phi), prompt-generator weights, base prompt.
Private to each client and never aggregated: the descriptor d_i.
"""
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from ..fl import Client, Server, compute_model_diff, evaluate
from ..models import get_model, PromptedModel, new_descriptor
from ..device import to_device, device_of
from .common import build_world, init_model, ckpt_path, pooled_acc


class MimirClient(Client):
    def __init__(self, client_id, train_loader, test_loader, feat_dim, seed, lam1=0.1, lam2=0.1):
        super().__init__(client_id, train_loader, test_loader)
        self.descriptor = new_descriptor(feat_dim, seed + client_id)
        self.lam1, self.lam2 = lam1, lam2

    def forward_fn(self, model):
        d = self.descriptor
        return lambda x: model(x, d)

    def local_train(self, global_model, epochs, lr, batch_size, seed=42):
        model = copy.deepcopy(global_model); ce = nn.CrossEntropyLoss()
        d = self.descriptor.to(device_of(model)).clone().requires_grad_(True)
        gp = list(model.prompt_gen.parameters())
        # phase 1: backbone + descriptor trained, prompt generator and P_base frozen
        for p in gp: p.requires_grad_(False)
        opt = torch.optim.SGD(list(model.backbone.parameters()) + [d], lr=lr)
        model.train(); tot = cnt = 0
        for ep in range(epochs):
            for x, y in self.train_loader(batch_size, seed + ep):
                x, y = to_device(model, x, y)
                opt.zero_grad(); loss = ce(model(x, d), y); loss.backward(); opt.step()
                tot += loss.item() * len(y); cnt += len(y)
        # phase 2: one extra pass updating the prompt generator and P_base (CE + L2 penalties)
        for p in gp: p.requires_grad_(True)
        for p in model.backbone.parameters(): p.requires_grad_(False)
        d = d.detach()
        opt2 = torch.optim.SGD(gp, lr=lr)
        for x, y in self.train_loader(batch_size, seed + 777):
            x, y = to_device(model, x, y)
            opt2.zero_grad()
            reg = self.lam1 * sum((p ** 2).sum() for n_, p in model.prompt_gen.named_parameters() if n_ != "p_base") \
                + self.lam2 * (model.prompt_gen.p_base ** 2).sum()
            (ce(model(x, d), y) + reg).backward(); opt2.step()
        for p in model.backbone.parameters(): p.requires_grad_(True)
        self.descriptor = d.detach().cpu().clone()     # private descriptors are stored on the CPU
        return compute_model_diff(global_model, model), tot / max(cnt, 1), self.num_samples

    def local_eval(self, model):
        return evaluate(model, self.test_loader, forward=lambda x: model(x, self.descriptor))


class MimirServer(Server):
    def global_eval(self, test_loader=None):
        """No single global test set exists for personalized models: pooled accuracy over all clients' local tests."""
        return self._pooled(), float("nan")

    def _pooled(self):
        self.model.eval(); c = n = 0
        with torch.no_grad():
            for cl in self.clients:
                for x, y in cl.test_loader:
                    x, y = to_device(self.model, x, y)
                    c += (self.model(x, cl.descriptor).argmax(1) == y).sum().item(); n += len(y)
        return c / max(n, 1)

    def per_client_acc(self):
        return {c.id: c.local_eval(self.model)[0] for c in self.clients}


def run_mimir(config, exclude_client_ids=(), world=None, lam1=0.1, lam2=0.1, name="mimir", save=True, update_log=None):
    base_clients, gtest, info = world or build_world(config, exclude_client_ids)
    model = PromptedModel(init_model(config, info))
    clients = []
    for c in base_clients:
        if c.id in set(exclude_client_ids):
            continue
        tl = DataLoader(c.train_ds, batch_size=config.batch_size); te = DataLoader(c.test_ds, batch_size=256)
        clients.append(MimirClient(c.id, tl, te, model.backbone.feat_dim, config.seed, lam1, lam2))
    srv = MimirServer(model, clients, gtest, config.frac_selected, config.local_epochs, config.lr, config.batch_size, config.seed)
    history = []
    for t in range(config.num_rounds):
        m = srv.train_one_round(t); m["per_client_acc"] = srv.per_client_acc(); history.append(m)
        if update_log is not None:
            update_log.add_round(t, srv.last_updates, {c.id: c.num_samples for c in clients}, srv.model)
        print(f"[{name}] round {t+1}/{config.num_rounds} loss={m['train_loss']:.4f} pooled_personalized_acc={m['global_acc']:.4f}")
    if save:
        torch.save({"model": model.state_dict(), "descriptors": {c.id: c.descriptor for c in clients},
                    "history": history, "config": config.as_dict()}, ckpt_path(config, name))
    return {"model": model, "clients": clients, "history": history, "update_log": update_log, "info": info, "config": config.as_dict(), "global_test": gtest}
