import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from .utils import compute_model_diff
from ..device import to_device


@torch.no_grad()
def evaluate(model, loader, forward=None):
    """Accuracy and mean cross-entropy of `model` on a loader."""
    model.eval(); ce = nn.CrossEntropyLoss(reduction="sum"); c = n = 0; loss = 0.0
    for x, y in loader:
        x, y = to_device(model, x, y)
        out = forward(x) if forward else model(x)
        loss += ce(out, y).item(); c += (out.argmax(1) == y).sum().item(); n += len(y)
    return (c / max(n, 1)), (loss / max(n, 1))


class Client:
    def __init__(self, client_id, train_loader, test_loader):
        self.id = client_id
        self.train_ds, self.test_ds = train_loader.dataset, test_loader.dataset
        self.test_loader = DataLoader(self.test_ds, batch_size=256, shuffle=False)
        self.num_samples = len(self.train_ds)

    def train_loader(self, batch_size, seed):
        g = torch.Generator().manual_seed(seed)
        return DataLoader(self.train_ds, batch_size=batch_size, shuffle=True, generator=g)

    def local_train(self, global_model, epochs, lr, batch_size, seed=42):
        """Train a copy of the global model; return (state-dict diff, mean train loss, num samples)."""
        model = copy.deepcopy(global_model); model.train()
        opt = torch.optim.SGD(model.parameters(), lr=lr); ce = nn.CrossEntropyLoss()
        tot = cnt = 0
        for ep in range(epochs):
            for x, y in self.train_loader(batch_size, seed + ep):
                x, y = to_device(model, x, y)
                opt.zero_grad(); loss = ce(model(x), y); loss.backward(); opt.step()
                tot += loss.item() * len(y); cnt += len(y)
        return compute_model_diff(global_model, model), tot / max(cnt, 1), self.num_samples

    def local_eval(self, model):
        return evaluate(model, self.test_loader)
