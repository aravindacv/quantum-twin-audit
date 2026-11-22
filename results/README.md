# Results files

| Folder | Source script | Contents |
|---|---|---|
| audit_quantum/ | 01 | `results.jsonl` (clean/attacked AUROC, flip rate, top-1, PDIS detection AUROC, bootstrap summary); `pgd_*_2.npz` for eps=2/255 |
| twin_attack/ | 03 | `results.jsonl` and per-seed, per-eps `.npz` (labels, clean and attacked outputs) for the 5 twins |
| diagnostics/ | 04 | `step5_partial_results.jsonl`: information-removal tests and the eps=8 strong attack |
| step10_attack_strength/ | 09 | `summary.txt`: printed output of the stronger-PGD and momentum-attack checks for seeds 201 and 202 |

## Files still to add from the Kaggle outputs (not available when this bundle was prepared)

- `audit_quantum/pgd_{bce,margin}_{4,8}.npz`  (Kaggle dataset `paper2-all-results`)
- `diagnostics/`: the complete `step5` results.jsonl including the eps=16 and transfer jobs (dataset `step5-results`)
- `larger_set/`: `step6` outputs (dataset `step6-results`)
- `twin_checkpoints/`: `twin_s*_best.pth` (dataset `twin-results`; add only if the file size is acceptable, otherwise archive on Zenodo)
- `examples/`: the three PNG figures from script 06 and its printed run times
- `quantum_extra_seeds/`: outputs of scripts 07-09 (Kaggle datasets `qseeds-results`, `step9-results`, `step10-results`); checkpoints `qarc_s201_best.pth`, `qarc_s202_best.pth` belong on Zenodo
