"""Evaluation helpers for the attacks. Images are expected in [0, 1] unless noted."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, precision_score, recall_score


def mse(original, reconstructed):
    return F.mse_loss(reconstructed.float(), original.float()).item()


def psnr(original, reconstructed, max_val: float = 1.0):
    m = mse(original, reconstructed)
    return float("inf") if m == 0 else float(10 * np.log10(max_val ** 2 / m))


def _gaussian_window(size, sigma, channels):
    g = torch.arange(size).float() - (size - 1) / 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2)); g = g / g.sum()
    w = (g[:, None] * g[None, :])[None, None]
    return w.repeat(channels, 1, 1, 1)


def ssim(original, reconstructed, max_val: float = 1.0, window: int = 11, sigma: float = 1.5):
    """Mean SSIM over a batch (N,C,H,W); Gaussian window, 'valid' region. Window shrinks for small images."""
    x, y = original.float(), reconstructed.float()
    if x.ndim == 3:
        x, y = x[None], y[None]
    c = x.shape[1]
    window = min(window, x.shape[-1] - (1 - x.shape[-1] % 2), x.shape[-2] - (1 - x.shape[-2] % 2))
    w = _gaussian_window(window, sigma, c)
    f = lambda t: F.conv2d(t, w, groups=c)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx ** 2, f(y * y) - my ** 2, f(x * y) - mx * my
    c1, c2 = (0.01 * max_val) ** 2, (0.03 * max_val) ** 2
    s = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx ** 2 + my ** 2 + c1) * (sxx + syy + c2))
    return s.mean().item()


def attack_accuracy(predictions, labels):
    p, l = np.asarray(predictions), np.asarray(labels)
    return float((p == l).mean())


def auc_score(scores, labels):
    l = np.asarray(labels)
    return float("nan") if len(np.unique(l)) < 2 else float(roc_auc_score(l, np.asarray(scores)))


def precision_recall(predictions, labels):
    return (float(precision_score(labels, predictions, zero_division=0)),
            float(recall_score(labels, predictions, zero_division=0)))


@torch.no_grad()
def backdoor_success_rate(model, triggered_loader, target_label: int, forward=None):
    """Fraction of triggered inputs classified as `target_label`.
    The loader should hold triggered samples whose true label is not the target."""
    model.eval(); hit = n = 0
    for x, _ in triggered_loader:
        out = forward(x) if forward else model(x)
        hit += (out.argmax(1) == target_label).sum().item(); n += len(x)
    return hit / n if n else float("nan")
