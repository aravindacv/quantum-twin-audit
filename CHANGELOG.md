# Changelog

## v1.2 (2026-12-03)
- Added the gain-matched classical twin control: training (script 13) and E500 attack (script 14).
- Added the analyses behind the paper that were run in November but not yet in the repo: six-class and rare-class
  analysis (10) and weight-drift / core-sensitivity mechanism check (11).
- Added the end-to-end sensitivity analysis on real lesions (12), the real-lesion attack figure (15) and the
  figure scripts (16, 17); figures A-F in `figures/`.
- Added `results/summary/v1.2_summary.json` with every number reported in the README.
- Finding: a classical core with reduced output spread reproduces 82% of the quantum models' robustness
  advantage over the plain twins; the advantage is not attributable to quantum effects. README rewritten accordingly.
- Correction: quantum seeds 201/202 were trained on GPU (script 07), not on CPU.
- Author list in CITATION.cff updated to the current manuscript (Roheet Bhatnagar no longer an author).

## v1.1 (2026-11-22)
- Added two extra quantum seeds (201, 202), their E500 attacks and the attack-strength checks (scripts 07-09); README updated.

## v1.0 (2026-11-21)
- Matched-twin adversarial audit: scripts 01-09 and results.
