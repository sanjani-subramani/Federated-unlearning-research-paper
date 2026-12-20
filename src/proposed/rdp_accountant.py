"""Renyi-DP accountant for the (optionally Poisson-subsampled) Gaussian mechanism, integer orders.

RDP of order a for one step with sampling rate q and noise multiplier sigma (sensitivity 1):
  q = 1 :  a / (2 sigma^2)
  q < 1 :  1/(a-1) * log sum_k C(a,k) (1-q)^(a-k) q^k exp((k^2-k)/(2 sigma^2))     (integer a)
RDP composes additively over steps; conversion to (eps, delta) uses the tight form
  eps = rdp(a) + log((a-1)/a) - (log(delta) + log(a)) / (a-1).
"""
import math
import numpy as np

DEFAULT_ORDERS = list(range(2, 65)) + [80, 96, 128, 192, 256, 384, 512]


def _logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def rdp_gaussian(order: int, sigma: float, q: float = 1.0) -> float:
    if sigma <= 0:
        return float("inf")
    if q >= 1.0:
        return order / (2 * sigma ** 2)
    if q <= 0.0:
        return 0.0
    terms = []
    for k in range(order + 1):
        logc = math.lgamma(order + 1) - math.lgamma(k + 1) - math.lgamma(order - k + 1)
        t = logc + k * math.log(q) + (order - k) * math.log1p(-q) + (k * k - k) / (2 * sigma ** 2)
        terms.append(t)
    return _logsumexp(terms) / (order - 1)


class RDPAccountant:
    def __init__(self, orders=None):
        self.orders = list(orders or DEFAULT_ORDERS)
        self.rdp = np.zeros(len(self.orders)); self.steps = 0

    def step(self, noise_multiplier: float, sample_rate: float = 1.0, num_steps: int = 1):
        self.rdp += num_steps * np.array([rdp_gaussian(a, noise_multiplier, sample_rate) for a in self.orders])
        self.steps += num_steps

    def get_epsilon(self, delta: float):
        """Returns (epsilon, best_order)."""
        best = (float("inf"), None)
        for a, r in zip(self.orders, self.rdp):
            eps = r + math.log((a - 1) / a) - (math.log(delta) + math.log(a)) / (a - 1)
            if eps < best[0]:
                best = (float(max(eps, 0.0)), a)
        return best

    def exhausted(self, target_epsilon: float, delta: float, noise_multiplier=None, sample_rate=1.0):
        """True if one more step would push epsilon above the target (when noise given), else if already above."""
        if noise_multiplier is None:
            return self.get_epsilon(delta)[0] > target_epsilon
        nxt = RDPAccountant(self.orders); nxt.rdp = self.rdp.copy()
        nxt.step(noise_multiplier, sample_rate)
        return nxt.get_epsilon(delta)[0] > target_epsilon


def calibrate_noise_multiplier(target_epsilon: float, delta: float, steps: int, sample_rate: float = 1.0,
                               lo: float = 0.3, hi: float = 5000.0, tol: float = 1e-3) -> float:
    """Smallest noise multiplier whose `steps` compositions stay within target_epsilon (bisection)."""
    def eps_for(s):
        acc = RDPAccountant(); acc.step(s, sample_rate, steps); return acc.get_epsilon(delta)[0]
    if eps_for(hi) > target_epsilon:
        raise ValueError("target epsilon unreachable even with the largest noise multiplier")
    while hi - lo > tol * lo:
        mid = (lo * hi) ** 0.5
        if eps_for(mid) > target_epsilon: lo = mid
        else: hi = mid
    return hi
