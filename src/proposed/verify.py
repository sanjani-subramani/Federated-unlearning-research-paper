"""Layer 3 (stretch): verifiable unlearning.

Option A, hash chain (always available): every training round is chained
    h_t = SHA256(h_{t-1} | param_hash_t | round | sorted (client, update digest))
The unlearning proof holds the head of the full chain, the head of a retained-only reference chain recomputed
without the forgotten clients, and hashes of the models before/after. The verifier recomputes both chains
from the round log.

Option B-lite, Pedersen commitments (Python big ints, no external crypto library): every client commits to a
fixed public random projection (k coordinates, quantised to integers) of its update. Because
Com(x1,r1)*Com(x2,r2) = Com(x1+x2, r1+r2), the verifier can check, for each round, that the published
retained-only aggregate sum_i w_i x_i (over retained clients only) opens the product of the retained
commitments raised to their weights, and that no forgotten client's commitment is part of it.

WHAT THIS PROVES: integrity of the logged training history and that the retained-only reference aggregate was
formed from exactly the committed retained updates. WHAT IT DOES NOT PROVE: that the unlearned model
statistically forgot anything, nor that the server ran dp_unlearn honestly (that needs proofs of the
distillation computation, which is future work). Paillier encryption of PVFUnlearn is not implemented.
Blinding factors are derived from a master key that stands for the clients' private randomness (a real deployment keeps them at the clients). The log keeps the k quantised projection values x_q per update (small integers); an audit may recompute them from the raw updates.
"""
import hashlib, hmac, json, secrets
import torch
from .update_log import flat, state_hash


# ---------------- group: 1536-bit safe prime p = 2^1536 - 2^1472 - 1 + 2^64 (floor(2^1406 pi) + 741804) -------
def _pi_fixed(bits):
    g = bits + 64; one = 1 << g
    def atan_inv(x):
        s = t = one // x; x2 = x * x; n = 1; sign = -1
        while t:
            t //= x2; n += 2; s += sign * (t // n); sign = -sign
        return s
    return (16 * atan_inv(5) - 4 * atan_inv(239)) >> 64


_P = None
def _prime():
    global _P
    if _P is None:
        _P = 2 ** 1536 - 2 ** 1472 - 1 + 2 ** 64 * (_pi_fixed(1406) + 741804)
    return _P


class PedersenScheme:
    def __init__(self, k=8, scale=2 ** 16, proj_seed=1234, master_key=None):
        self.p = _prime(); self.q = (self.p - 1) // 2
        self.g = 4                                              # a square: generates the order-q subgroup
        hs = int.from_bytes(hashlib.sha512(b"pedersen-h-generator-v1").digest() * 3, "big") % self.p
        self.h = pow(hs, 2, self.p)                             # hash-derived, so log_g(h) is unknown
        self.g_inv, self.h_inv = pow(self.g, -1, self.p), pow(self.h, -1, self.p)
        self.k, self.scale, self.proj_seed = k, scale, proj_seed
        self.master_key = master_key or secrets.token_bytes(32)  # stands for the clients' private randomness
        self._proj = None

    def _projection(self, d):
        if self._proj is None or self._proj.shape[1] != d:
            gen = torch.Generator().manual_seed(self.proj_seed)
            self._proj = torch.randn(self.k, d, generator=gen) / d ** 0.5
        return self._proj

    def quantise(self, vec):
        z = self._projection(vec.numel()) @ vec.float()
        return [int(round(float(v) * self.scale)) for v in z]

    def _r(self, t, c, j):
        mac = hmac.new(self.master_key, f"{t}|{c}|{j}".encode(), hashlib.sha256).digest()
        return int.from_bytes(mac[:16], "big")                  # 128-bit blinding value

    def _pow(self, base, base_inv, e):
        return pow(base, e, self.p) if e >= 0 else pow(base_inv, -e, self.p)

    def com(self, x, r):
        return (self._pow(self.g, self.g_inv, x) * self._pow(self.h, self.h_inv, r)) % self.p

    def commit_update(self, vec, client, t):
        xs = self.quantise(vec); rs = [self._r(t, client, j) for j in range(self.k)]
        return {"x_q": xs, "com": [hex(self.com(x, r)) for x, r in zip(xs, rs)]}   # x_q: k small integers per update

    def client_open_aggregate(self, t, clients, weights):
        """What the clients (not the server) reveal: sum of w_i * r_i over the given clients."""
        return [sum(weights[c] * self._r(t, c, j) for c in clients) for j in range(self.k)]


# ---------------- hash chain --------------------------------------------------------------------------------
def _round_digest(prev, rec, exclude):
    h = hashlib.sha256(prev.encode())
    h.update(rec["param_hash"].encode()); h.update(str(rec["round"]).encode())
    for c in sorted(rec["digest"]):
        if c in exclude: continue
        h.update(f"{c}:{rec['digest'][c]}".encode())
    return h.hexdigest()


def chain_heads(round_records, exclude=()):
    h = "genesis"
    for rec in round_records:
        h = _round_digest(h, rec, set(exclude))
    return h


# ---------------- proof -------------------------------------------------------------------------------------
def generate_proof(model_before, model_after, round_hashes, forget_id, scheme=None, updates_getter=None, dp=None):
    """round_hashes: UpdateLog.rounds. forget_id: id or list of ids. If a Pedersen `scheme` and an
    `updates_getter(t) -> {client: diff}` are given, a commitment proof of the retained-only aggregates is added."""
    ids = sorted(forget_id) if isinstance(forget_id, (list, tuple, set)) else [forget_id]
    proof = {"forget_ids": ids, "rounds": len(round_hashes),
             "chain_head_full": chain_heads(round_hashes),
             "chain_head_retained": chain_heads(round_hashes, exclude=ids),
             "model_before_hash": state_hash(model_before.state_dict()),
             "model_after_hash": state_hash(model_after.state_dict()),
             "dp": dp, "pedersen": None}
    if scheme is not None:
        per_round = []
        for rec in round_hashes:
            t = rec["round"]; ret = [c for c in rec["selected"] if c not in ids]
            if not ret: per_round.append(None); continue
            xq = {c: rec["commit"][c]["x_q"] for c in ret} if updates_getter is None else \
                 {c: scheme.quantise(flat(updates_getter(t)[c])) for c in ret}
            X = [sum(rec["weights"][c] * xq[c][j] for c in ret) for j in range(scheme.k)]
            R = scheme.client_open_aggregate(t, ret, rec["weights"])
            per_round.append({"retained": ret, "X": X, "R": R})
        proof["pedersen"] = per_round
    proof["proof_hash"] = hashlib.sha256(json.dumps({k: v for k, v in proof.items() if k != "proof_hash"},
                                                    sort_keys=True, default=str).encode()).hexdigest()
    return proof


def verify_proof(proof, round_hashes, scheme=None, model_after=None, model_before=None):
    """Returns (ok, report). Recomputes everything it can from `round_hashes` (the audited log)."""
    rep = {}
    ids = proof["forget_ids"]
    rep["rounds_match"] = proof["rounds"] == len(round_hashes)
    rep["chain_full"] = chain_heads(round_hashes) == proof["chain_head_full"]
    rep["chain_retained"] = chain_heads(round_hashes, exclude=ids) == proof["chain_head_retained"]
    rep["forgotten_excluded_from_reference"] = (proof["chain_head_retained"] != proof["chain_head_full"]
        or all(not (set(ids) & set(r["selected"])) for r in round_hashes))
    body = {k: v for k, v in proof.items() if k != "proof_hash"}
    rep["proof_hash"] = hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest() == proof["proof_hash"]
    if model_after is not None:
        rep["model_after_matches"] = state_hash(model_after.state_dict()) == proof["model_after_hash"]
    if model_before is not None:
        rep["model_before_matches"] = state_hash(model_before.state_dict()) == proof["model_before_hash"]
    rep["model_changed"] = proof["model_before_hash"] != proof["model_after_hash"]
    if proof.get("pedersen") is not None and scheme is not None:
        ok = True
        for rec, entry in zip(round_hashes, proof["pedersen"]):
            if entry is None: continue
            if set(entry["retained"]) & set(ids): ok = False; break
            for j in range(scheme.k):
                prod = 1
                for c in entry["retained"]:
                    prod = (prod * pow(int(rec["commit"][c]["com"][j], 16), rec["weights"][c], scheme.p)) % scheme.p
                if prod != scheme.com(entry["X"][j], entry["R"][j]): ok = False; break
            if not ok: break
        rep["pedersen_homomorphic_check"] = ok
    return all(rep.values()), rep
