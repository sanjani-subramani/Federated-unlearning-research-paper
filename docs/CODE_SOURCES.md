# Code sources (Phase 1)

Author: Sanjani Subramani. Clones live in `third_party/` and are git-ignored (not pushed). Search date: 2026-12-19, using `gh search repos`, web search, and scanning the paper pages for code links.
Searches are not exhaustive: "not found" means not found by these methods.

| Item | Official code found? | URL | Commit | License |
|---|---|---|---|---|
| Mimir (IEEE TMC 2025) | NOT found | - | - | - |
| ZeroFU (IJCAI 2025, doi 10.24963/ijcai.2025/733) | NOT found (no code link on the IJCAI page) | - | - | - |
| FUIA (arXiv 2502.14558) | NOT found (no code link in the arXiv HTML text) | - | - | - |
| PVFUnlearn (IEEE TDSC 2026) | NOT found; the name matched no paper or repo in search | - | - | - |
| FedEraser (IEEE IWQoS 2021) | Original release is a Dropbox zip named in the paper. A GitHub repo `webbrain-one/FedEraser-Code` says it is the paper's code (README links the same Dropbox zip). It is a third-party upload, so I cannot confirm it is byte-identical to the authors' release. | https://github.com/webbrain-one/FedEraser-Code | 43244e3bc34319845e49cf4ad660b813322c764c | none declared |
| FedMUA (IEEE TIFS 2025, arXiv 2501.11848) | Found: the repo linked from the paper's arXiv HTML. Its README says it builds on FedEraser's code. | https://github.com/ity207/FedMUA | 3a12b602611ff2a31160330d6769921868075b25 | none declared |
| FLamby (dataset tooling) | Yes (official, owkin) | https://github.com/owkin/FLamby | edacf54d5211520583b0133d55ac39b6fda8324b | MIT |

Notes
- No license file exists in the FedEraser or FedMUA repos. Without a license we have no explicit right to reuse or redistribute them. Treat them as reference only until the authors are asked or a license is added.
- FedMUA and the FedEraser mirror have near-identical file layouts, consistent with FedMUA's README. The FedMUA repo's last commit is dated 2023-11-27, earlier than its arXiv posting (Jan 2025); I did not check whether it matches the paper's final method.
- FUIA: not found by my search. The repo could still exist under a name my search missed. Contacting authors (Lei Zhou, Youwen Zhu) is an option.
- Mimir / ZeroFU: same first author group (Wenhan Wu et al.). No repository found. Best alternatives: reimplement Mimir from the paper, using FedEraser-style baselines (webbrain-one/FedEraser-Code) for comparison and FLamby/Flower tooling for data. Writing to the authors is the recommended first step.
- PVFUnlearn: the exact title is needed. Related verifiable-FU papers surfaced by search (not confirmed to be it, no code seen): VerFU (arXiv 2603.29688), PrivEraserVerify (arXiv 2604.12348), VeriFi (arXiv 2205.12709).
