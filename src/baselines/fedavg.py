import copy
import torch
from ..fl import Server
from .common import build_world, init_model, ckpt_path


def run_fedavg(config, exclude_client_ids=(), world=None, name="fedavg", save=True, update_log=None):
    """Train a global model with FedAvg. Stores per-round metrics and every selected client's update."""
    clients, gtest, info = world or build_world(config, exclude_client_ids)
    clients = [c for c in clients if c.id not in set(exclude_client_ids)]
    model = init_model(config, info)
    init_state = copy.deepcopy(model.state_dict())
    srv = Server(model, clients, gtest, config.frac_selected, config.local_epochs, config.lr, config.batch_size, config.seed)
    history, updates = [], []
    for t in range(config.num_rounds):
        m = srv.train_one_round(t)
        m["per_client_acc"] = srv.per_client_acc()
        history.append(m)
        if update_log is not None:
            update_log.add_round(t, srv.last_updates, {c.id: c.num_samples for c in clients}, srv.model)
        updates.append({"selected": m["selected"], "updates": {k: v for k, v in srv.last_updates.items()},
                        "weights": {c.id: c.num_samples for c in clients}})
        print(f"[{name}] round {t+1}/{config.num_rounds} loss={m['train_loss']:.4f} global_acc={m['global_acc']:.4f}")
    result = {"model": model, "history": history, "updates": updates, "init_state": init_state,
              "clients": clients, "global_test": gtest, "info": info, "config": config.as_dict()}
    if save:
        torch.save({"model": model.state_dict(), "history": history, "updates": updates, "init_state": init_state,
                    "config": config.as_dict()}, ckpt_path(config, name))
    return result
