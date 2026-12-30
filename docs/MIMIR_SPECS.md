# Mimir specifications extracted for re-implementation

Author: Sanjani Subramani. Source: the Mimir paper (IEEE TMC vol. 24, no. 10, 2025), read from the local PDF. Everything here is paraphrased in my own words; section/equation numbers refer to that paper. Items marked **[NOT SPECIFIED]** are not in the paper text I could extract (the two algorithm boxes and most figures/tables are images, so they were not readable as text; Table III/IV numbers were not extracted either).

## 0. Important differences from the Phase 2 task description
1. The paper evaluates on MNIST, SVHN, Fashion-MNIST and CIFAR-10. **FEMNIST is not used.** FEMNIST here is our own extension.
2. There are **no per-client generators** and no client-local GAN during FL training. Personalization uses a shared prompt generator, a shared base prompt and a private per-client descriptor. The only generator (DG) appears at unlearning time and is trained adversarially against the student.
3. Aggregation covers everything except the private descriptor: backbone (feature extractor and head), prompt generator weights and the base prompt are averaged. Prompts "stay local" only in the sense that each client's descriptor does.
4. The paper uses one small CNN for every dataset; ResNet is only mentioned as an example backbone.

## 1. Backbone (Sec. VI-A2, "unless otherwise specified")
- Conv block 1: 2D conv, 32 output channels, 5x5 kernel, stride 1, no padding, ReLU, 2x2 max-pool.
- Conv block 2: same, 64 output channels.
- Flatten, fully connected layer with 512 units, ReLU. This is the feature vector f_theta (dimension 512).
- Head phi: final linear layer from 512 to the number of classes.
- The split follows FedRep/GPFL: theta = everything before the last FC layer, phi = the last FC layer.
- Per-dataset differences: only the input channel count and flattened size change (not stated explicitly; follows from the geometry).

## 2. FL hyper-parameters
| Item | Paper |
|---|---|
| Clients | 10 (also 5/15/20/50 in a scalability study) |
| Fraction per round (join ratio) | 1.0 |
| Heterogeneity | pathological label skew, or Dirichlet with concentration 0.01 or 0.1 |
| Learning rate | 0.005 |
| Local training length "Tl" | 3 (the paper does not say whether epochs or iterations; the complexity section calls it local iterations) -- ambiguous |
| Batch size | 32 |
| L2 weights lambda1 = lambda2 | 0.1 (swept over 0.05, 0.1, 0.2, 0.5) |
| Optimizer | **[NOT SPECIFIED]** (equations are plain gradient descent) |
| Communication rounds T | **[NOT SPECIFIED]** |
| Momentum / weight decay | **[NOT SPECIFIED]** |

## 3. Mimir personalization components (Sec. IV-B)
- Learnable pieces: backbone weights, base prompt P_base (1 x l_theta), prompt-generator weights (W_Q, W_K, W_V, W_proj), and one private descriptor d_i per client (length l_theta, i.e. 512).
- Prompt generation (Eq. 7): P_i = P_base + transpose(softmax(Q K^T / sqrt(l_k)) V W_proj), with Q computed from the descriptor and K, V from the base prompt. Internal sizes l_k and l_v **[NOT SPECIFIED]**.
- Attachment (Eq. 8): the prompt is multiplied element-wise (Hadamard) with the backbone feature f_theta, then rescaled so the result has the same L2 norm as f_theta. The prompt acts on the 512-d feature, not on the input image. The paper contrasts this with concatenation-style prompts.
- Head (Eq. 9): logits = phi(refined feature).
- Local training: freeze P_base and generator; train backbone, head and d_i with cross-entropy (Eq. 10-11). Then a second pass updates the generator and P_base with cross-entropy plus L2 penalties (Eq. 12-13). Whether that pass is one epoch or one step **[NOT SPECIFIED]**.
- Server: weighted FedAvg of everything except d_i.

## 4. Unlearning components (Sec. IV-C)
- Participants: a retained-client teacher T_R (backbone + d_r), a forgotten-client teacher T_F (backbone + d_f), a student S (initialised with the same structure, uses d_r), and a data generator DG. It is described as peer-to-peer: one retained client r and one forgotten client f.
- Frozen during unlearning: P_base, generator weights, all descriptors. Only the student backbone/head (and DG) are trained.
- Generator DG: noise z from N(0,1); linear layers, reshape, batch-norm, up-sampling, convolution, batch-norm, LeakyReLU, producing a pseudo-image (Eq. 14). Noise size, widths, number of layers, output activation and discriminator: **[NOT SPECIFIED]**. There is no separate discriminator in the text: the student plays the adversary.
- Losses:
  - L_F (Eq. 15): one minus cosine similarity between the student's feature (with d_r) and the forgotten teacher's feature (with d_f).
  - L_K (Eq. 16): temperature-scaled KL divergence times tau squared. The equation names the forgotten teacher's output, the surrounding text says retained teacher; **ambiguous**. 
  - L_att (Eq. 17): distance between L2-normalised channel-averaged squared-activation maps of selected activation layers of theta, teacher vs. student.
- Student objective (Eq. 18): L_S = L_F + beta L_K + gamma L_att, minimised.
- Generator objective (Eq. 19): maximise L_F + beta L_K (L_att deliberately excluded).
- Alternation: student and generator are updated in turns; Algorithm 2 has outer unlearning rounds (T_u) and inner KD rounds (T_k) per outer round, then one generator update. Values of T_u, T_k: **[NOT SPECIFIED]** (text says "tau = 2" in the unlearning phase; tau is used both as temperature and as a synchronization gap in the theory, so which role is meant is ambiguous).
- beta = 5.0, gamma = 2.0 (swept: beta in {0.5, 1, 5, 10}, gamma in {0.1, 0.5, 2, 10}).
- Student/generator learning rates and optimizers: **[NOT SPECIFIED]** (the theory section mentions separate rates).
- Batch of pseudo-samples B: **[NOT SPECIFIED]**.

## 5. Evaluation protocol (Sec. VI-A4, VI-B)
- One forgotten client C_f, one retained client C_r at a time; labels overlap across clients.
- Metrics: (i) accuracy on retained and forgotten client data compared with the retrained model, target is closeness; (ii) membership-inference attack precision/recall using a logistic-regression attacker on refined features; (iii) backdoor attack success rate (3x3 white trigger in the bottom-right corner on the forgotten client's most frequent class, label shifted by one); (iv) L2 distance of per-layer weights between unlearned and retrained models; (v) runtime.
- Baselines in the paper: FedMM and FedGKT (data-free, adapted), plus FedEraser, FedRecovery, Knot, AdaClipping.
- Clients 10, Dirichlet 0.01 / 0.1, datasets MNIST, SVHN, Fashion-MNIST, CIFAR-10. Reported numbers are in tables that were not text-extractable; we do not reuse any.

## 6. Deviations and observed problems in this implementation
- L_att uses the **squared** L2 distance between the normalised attention maps. With the plain norm the gradient keeps unit length when student and teacher agree (their state at the start of unlearning), and unlearning destroyed the model.
- **Descriptor as additive offset.** With attention alone the descriptor had no effect (512 scalar tokens give an almost uniform attention map). The prompt is now `P_base + attention output + d_i`, with `d_i` starting at zero. Measured on FEMNIST (50 clients, 80 rounds, E=2, lr 0.1, seed 42): pooled accuracy 0.822 with own descriptors, 0.271 with zeroed, 0.770 with swapped descriptors. A client that never took part is served the mean descriptor.
- The phase-2 L2 penalty is applied on every mini-batch, which shrinks `P_base` and the attention weights to near zero, so the prompt is essentially the descriptor. Applying the penalty once per pass was tried and dropped: training at lr 0.2 became unstable.
- **Open problem: unlearning does not work yet.** Measured with `scripts/eval_forget_term.py` (50 clients, 80 rounds, E=2, lr 0.1, seed 42, forgotten clients 0, 1 and 2 one at a time; results in `results/forget_term/seed_42.json`). Distance to retrain is the absolute difference in accuracy on the forgotten client; means over the three clients:

| Forgetting term L_F | Mimir: distance | Mimir: retained acc. | Proposed (eps=10): distance | Proposed: retained acc. |
|---|---|---|---|---|
| no unlearning | 0.027 | 0.823 | 0.027 | 0.823 |
| kept (paper, Eq. 15) | 0.522 | 0.294 | 0.114 | 0.722 |
| removed | 0.445 | 0.387 | 0.115 | 0.723 |
| sign reversed | 0.771 | 0.009 | 0.114 | 0.721 |

- The suspected cause (L_F pulling the student toward the forgotten client's features) is **not** supported: removing or reversing the term does not move either method toward retraining. No variant was adopted; the code keeps the paper's form (`forget_weight=1`).
- Plain Mimir unlearning is **unstable**: with the term kept, retained accuracy is 0.756 for client 0 but 0.005 for client 1 and 0.121 for client 2 (the model is destroyed). Earlier runs only tried client 0. The clipped student gradients of the proposed method avoid this collapse, but its retained accuracy still falls by about 0.10. The cause of that drop was not isolated.
