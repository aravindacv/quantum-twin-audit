# Adversarial Robustness of a Hybrid Quantum-Classical Dermoscopy Model Is Reproduced by a Gain-Matched Classical Layer

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24444511.svg)](https://doi.org/10.5281/zenodo.24444511)

Code, protocol and results files for the Paper 2 study by C. V. Aravinda, Kiran Raja, Udaya Kumar Reddy K. R. and
Arjun B. C. (manuscript in preparation; earlier working title *"Matched-Twin Adversarial Audit of a
Quantum-Classical Skin Lesion Classifier"*, used for the v1.0 and v1.1 archives).

## What this repository contains

A dual-stream hybrid classifier for multimodal skin-lesion diagnosis (MILK10k: paired clinical and
dermoscopic images + 7 MONET concept scores) whose 10-qubit circuit is compared with two classical controls that
share everything else (encoders, bottleneck, ACRM, loss, optimiser, schedule, data split):

- a **plain classical twin**: 10->7->10 tanh core, 157 parameters vs 150 circuit weights;
- a **gain-matched classical twin** (added in v1.2): the same tanh core multiplied by a fixed gain g = 0.1065,
  chosen so that its output spread on real lesions approaches the circuit's.

All models are attacked with one white-box PGD protocol (E500, eps = 8/255, worse of BCE and margin losses).

## Main result (v1.2)

| Family | Models | Mean AUROC drop, all classes | Mean drop, six well-populated classes | Clean AUROC (E500) |
|---|---|---|---|---|
| Plain classical twin | 5 (seeds 101-105) | 0.212 | 0.212 | 0.803-0.824 |
| Gain-matched classical twin | 3 (seeds 301-303) | **0.131** | **0.142** | 0.788-0.808 |
| Quantum circuit | 3 (original, 201, 202) | 0.113 | 0.136 | 0.789-0.818 |

- Gain-matched vs plain twin: -0.081 [95% lesion-bootstrap CI -0.102, -0.062]; all three gain-matched drops are
  below all five twin drops (exact permutation test over models, p = 1/56).
- Quantum vs gain-matched: -0.018 [-0.035, -0.003], p = 0.35 (six classes: -0.006 [-0.017, +0.006], p = 0.50).
- The gain-matched twins reproduce **82%** of the quantum-twin gap.

**Interpretation.** The hybrid models are more robust than the plain twins, but a classical core with reduced
output spread reproduces most of that robustness. The effect is explained by a bounded, low-output-spread
bottleneck, not by quantum effects. End-to-end sensitivity (script 12) shows that the circuit's low output spread
is amplified back by the read-out layers, so the mechanism is not simply "low gain"; only the original checkpoint
(seed not recorded) has a clearly smaller input gradient, and it remains an unexplained single run.

Earlier results (v1.0 and v1.1) are kept below for traceability; their interpretation is superseded by the table above.

<details><summary>v1.0 and v1.1 results (quantum vs plain twins only)</summary>

| Evaluation set | Quantum (original checkpoint) | Twins (5 seeds, mean +/- SD) | Difference [95% CI] |
|---|---|---|---|
| E200 (first 200 validation lesions) | 0.058 | 0.227 +/- 0.021 | -0.169 [-0.186, -0.114] |
| E500 (stratified, 500 lesions) | 0.061 | 0.212 +/- 0.028 | -0.151 [-0.180, -0.126] |

Extra quantum seeds: 201 drop 0.1248, 202 drop 0.1533. Stronger PGD (30 steps x 2 restarts) and a momentum attack
change the drops of seeds 201 and 202 by less than 0.002 (`results/step10_attack_strength/summary.txt`).
</details>

Caveats: all models draw most of their clean AUROC from the MONET metadata (about 0.77 of 0.80 with images
blanked) and the metadata channel is not attacked; three quantum and three gain-matched seeds; the gain match is
partial (core output spread 0.048-0.053 vs the circuit's 0.026); circuits are simulated classically.

## Layout

```
scripts/                       one self-contained Kaggle cell per step, run in this order
  01_audit_quantum_pgd.py            corrected PGD audit of the quantum checkpoint (E200)
  02_train_twins.py                  trains the 5 classical twins (seeds 101-105)
  03_attack_twins_and_test.py        same PGD on the twins + pre-specified decision rule (E200)
  04_diagnostics_gradient_masking.py information-removal tests, stronger attack, eps=16, transfer attack
  05_larger_stratified_set.py        500-lesion stratified set, quantum vs twins, eps=8
  06_example_figures_runtimes.py     4 example lesions (Fig. 4-6) and measured run times
  07_train_extra_quantum_seeds.py    two extra quantum seeds (201, 202) with the twin recipe; uses an exact PyTorch
                                     state-vector simulator (checked against PennyLane to 8e-8)
  08_attack_extra_quantum_seeds.py   attacks the new seeds on E500 and re-tests against the twins (H2, permutation test)
  09_attack_strength_checks.py       stronger PGD and momentum-attack checks for the new seeds (CPU, about 3 h)
  10_six_class_and_rare_class_analysis.py   six-class model-level test, per-class CIs, rare classes (CPU, 2 min)
  11_mechanism_weight_drift_core_sensitivity.py  circuit/twin weight drift and core Jacobian (CPU, 3 min)
  12_end_to_end_sensitivity.py       core, branch and input-gradient sensitivity on real lesions; derives g (CPU, 1 min)
  13_train_gain_matched_twin.py      trains the gain-matched twin, seeds 301-303 (GPU T4, 40 min)
  14_attack_gain_matched_twins_E500.py  attacks them on E500 and compares all three families (GPU T4, 25 min)
  15_real_lesion_attack_figure.py    real-lesion figure: median model per family, random lesions (CPU, 5 min)
  16_make_paper_figures.py           figures A-E from the reported numbers (local)
  17_render_fig_f_from_npz.py        figure F from results/real_lesions/fig_f_data.npz (local)
figures/                       figures A-F (PDF and PNG) and LaTeX figure blocks with captions
results/                       result files produced by the scripts (see results/README.md)
```

## Protocol in one paragraph

Lesion-level 85/15 split (random_state=42) -> 786 validation lesions. E200 = first 200 validation lesions;
E500 = all validation lesions positive for any of BEN_OTH, DF, INF, MAL_OTH, VASC plus a seeded random fill to
500. PGD: joint L-inf attack on both images, eps in {2,4,8}/255 (16/255 for the strong attack), 20 steps,
step eps/4, random start, best iterate per sample, evaluation-mode gradients, cuDNN disabled around the GRU
backward pass. Losses: BCE on logits recovered from the sigmoid outputs, and a margin loss; the worse AUROC
drop is reported. Decision rule: quantum advantage at a given eps iff quantum drop < twin mean - 2 SD **and**
the 95% lesion-bootstrap interval of (quantum - twin mean) lies entirely below zero.

## Running

The scripts are written for Kaggle notebooks (GPU T4) with these inputs attached: the MILK10k files
(`milkydatset`, `skinmilk` paths are set at the top of each script), the quantum checkpoint
`QUANTUM_ARC_v3_COMPLETE.pth`, and the outputs of earlier steps where a script says so. Paths are constants near
the top of each file. Set `AUDIT_SMOKE=1` for a quick code-path test on random data (numbers are meaningless).

## Data

MILK10k is **not** redistributed here; obtain it from the ISIC archive under its own terms and licence.
Only derived results (scores, attacked-output arrays, metrics) are included.

## Licence and citation

Code: MIT (see LICENSE). If you use this work, cite the archive (concept DOI 10.5281/zenodo.24444511, which always
resolves to the latest version) and the paper once published (see CITATION.cff).
