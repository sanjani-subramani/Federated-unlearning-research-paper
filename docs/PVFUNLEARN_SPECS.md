# PVFUnlearn verification scheme: notes for our Layer 3

Author: Sanjani Subramani. Paraphrased from the local PVFUnlearn PDF (IEEE TDSC, early access 2026). Equation numbers are that paper's.

## Setting
Three tiers: clients, edge servers, a cloud server. Federated learning and federated unlearning run over this hierarchy; edge servers may be malicious, so aggregation and unlearning must be auditable. Unlearning follows the FedEraser style: for each past round in which the target client participated, the remaining clients do a few calibration epochs from the calibrated model and only the **sign** of the calibrated update is used, combined with the **magnitudes** that the clients originally submitted.

## Building blocks
1. **Paillier additive homomorphic encryption.** Enc(a)·Enc(b) = Enc(a+b) and Enc(a)^k = Enc(k·a). Edge and cloud servers add encrypted updates without seeing them.
2. **Pedersen commitments.** Com(x, r) = g^x · h^r in a prime-order group where log_g(h) is unknown. Perfectly hiding, computationally binding, additively homomorphic: Com(x1,r1)·Com(x2,r2) = Com(x1+x2, r1+r2).

## Protocol (per round t)
- A client splits its update into a sign vector s and a magnitude vector m (Eq. 4-6). Only m is encrypted (coordinate-wise Paillier, Eq. 7) and committed (Eq. 8, with a random blinding vector r whose encryption R is also sent, Eq. 9). The sign vector travels in the clear and acts as a coefficient.
- **Edge aggregation:** the edge server raises each client's ciphertext, commitment and blinding ciphertext to the power (weight × sign), multiplies them (Eq. 10-13), obtaining an encrypted edge update and a matching commitment (Eq. 14).
- **Cloud aggregation:** same weighting over edge servers (Eq. 15-18). The cloud decrypts the aggregate update and the aggregated blinding factor and **checks that the commitment equals g^(update) h^(blinding)** for every coordinate (Eq. 19). If it holds, the model is updated (Eq. 20).
- **Edge-level unlearning:** for each round the target client took part in, the target is removed from the participant set; remaining clients send only fresh calibration **signs** (Eq. 21-22). The edge server re-aggregates using the new signs with the old encrypted magnitudes and recomputes the matching commitment (Eq. 23-27).
- **Server-level unlearning:** the cloud decrypts and again checks commitment consistency (Eq. 28-29), extracts the calibrated sign (Eq. 30), then merges it with the retained edge aggregates, which keep their original magnitudes (Eq. 31 onwards), to finish a verifiable calibrated model.
- **What is verified:** that every aggregation and unlearning step used exactly the originally committed client inputs (nothing fabricated, replaced or silently altered by an edge server), and that the target client's contribution was excluded in the recomputed aggregates.

## Not covered / gaps
- Verification checks **integrity of the computation** (inputs and aggregation), not whether a trained model statistically "forgot" the data.
- Group size, key sizes, quantisation of real-valued updates into group exponents, and the cost of per-coordinate commitments are not detailed in the extracted text.

## What we implement (`src/proposed/verify.py`)
- **Option A (hash chain):** a per-round chain hash binds the global-model hash, the participant list and per-update digests. The unlearning proof contains the head of the original chain, the head of a "retained-clients-only" reference chain recomputed without the forgotten client, the hashes of the original and unlearned model, and the DP parameters. The verifier recomputes both chains from the logged updates.
- **Option B-lite (Pedersen):** a real Pedersen scheme over a safe-prime group (Python big integers) applied to quantised random linear projections of each update, not to every coordinate (cost). Homomorphism lets the verifier check that each round's published aggregate matches the committed client inputs and that the retained-only aggregate excludes the forgotten client. No Paillier encryption: updates are visible to the auditor in our setting.
- Not implemented: Paillier encryption, the edge/cloud hierarchy, sign/magnitude calibration.
