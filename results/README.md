# Results files

| Folder | Source script | Contents | In repo |
|---|---|---|---|
| audit_quantum/ | 01 | `results.jsonl` (clean/attacked AUROC, flip rate, top-1, PDIS detection AUROC, bootstrap summary); `pgd_*.npz` | partly (eps 2/255) |
| twin_attack/ | 03 | `results.jsonl` and per-seed, per-eps `.npz` (labels, clean and attacked outputs) for the 5 twins | yes |
| diagnostics/ | 04 | information-removal tests and the eps=8 strong attack | partly |
| step10_attack_strength/ | 09 | `summary.txt`: stronger-PGD and momentum-attack checks for seeds 201 and 202 | yes |
| larger_set_E500/ | 05 | E500 attacks of the original quantum model and the 5 twins (`quantum_*`, `twin10*_*` npz + results.jsonl) | add from Kaggle `step6-results` |
| quantum_extra_seeds/ | 07-09 | training log of seeds 201/202, their E500 attacks, step-10 attack npz | add from `qseeds-results` (results.jsonl only), `step9-results`, `step10-results` |
| analysis/ | 10, 11, 12 | `cell2_six_class_results.json`, `cell3_mechanism.json`, `cell3b_endtoend.json` | add from the Kaggle outputs |
| gain_matched_twin/ | 13 | `training_log.txt` (printed output); `results.jsonl` | log yes; jsonl from `gtwin-results` |
| gain_matched_attack_E500/ | 14 | E500 attacks of seeds 301-303 (`gtwin30*_*` npz), `results.jsonl`, `step12_summary.json` | add from `step12-results` |
| real_lesions/ | 15 | `fig_f_data.npz`: the six lesions, clean/attacked probabilities and attacked dermoscopic images | yes |
| summary/ | all v1.2 steps | `v1.2_summary.json`: every number reported in the v1.2 README, copied from the Kaggle printouts | yes |

Model checkpoints (`*.pth`: twins, gain-matched twins, quantum seeds) are excluded from git by `.gitignore`.
They are kept as Kaggle datasets (`twin-results`, `gtwin-results`, `qseeds-results`, model `quantum-arc-v3-best`)
and should be deposited on Zenodo if a journal asks for them.
