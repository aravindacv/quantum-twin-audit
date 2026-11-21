# Matched-twin adversarial audit of a quantum-classical skin-lesion classifier

Code, protocol and results files for the manuscript
*"Matched-Twin Adversarial Audit of a Quantum-Classical Skin Lesion Classifier:
Lower Image-Perturbation Sensitivity in a Metadata-Dominated Model"*
(C. V. Aravinda, Kiran Raja, Udaya Kumar Reddy K. R., Arjun B. C., Roheet Bhatnagar).

## What this repository contains

A dual-stream hybrid classifier for multimodal skin-lesion diagnosis (MILK10k: paired clinical and
dermoscopic images + 7 MONET concept scores) whose 10-qubit circuit is compared with a **matched classical
twin** (10->7->10 tanh core, 157 parameters vs 150 circuit weights; same encoders, ACRM, loss, optimiser,
schedule). All models are attacked with one white-box PGD protocol and a decision rule fixed before the twin
experiments.

Headline results (macro-AUROC drop under PGD, worse of BCE and margin losses, eps = 8/255):

| Evaluation set | Quantum (1 checkpoint) | Twins (5 seeds, mean +/- SD) | Difference [95% CI] |
|---|---|---|---|
| E200 (first 200 validation lesions) | 0.058 | 0.227 +/- 0.021 | -0.169 [-0.186, -0.114] |
| E500 (stratified, 500 lesions) | 0.061 | 0.212 +/- 0.028 | -0.151 [-0.180, -0.126] |

Important caveats (see the paper): all models draw most of their clean AUROC from the MONET metadata
(about 0.77 of 0.80 with images blanked); the metadata channel is not attacked; the quantum side is a single
trained checkpoint unless the extra-seed results (script 07) are added; the circuit is simulated classically.

## Layout

```
scripts/                       one self-contained Kaggle cell per step, run in this order
  01_audit_quantum_pgd.py            corrected PGD audit of the quantum checkpoint (E200)
  02_train_twins.py                  trains the 5 classical twins (seeds 101-105)
  03_attack_twins_and_test.py        same PGD on the twins + pre-specified decision rule (E200)
  04_diagnostics_gradient_masking.py information-removal tests, stronger attack, eps=16, transfer attack
  05_larger_stratified_set.py        500-lesion stratified set, quantum vs twins, eps=8
  06_example_figures_runtimes.py     4 example lesions (Fig. 4-6) and measured run times
  07_train_extra_quantum_seeds.py    extra quantum seeds with the twin recipe (optional)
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

Code: MIT (see LICENSE). If you use this work, cite the paper (see CITATION.cff; add the archive DOI after
the Zenodo release is created).
