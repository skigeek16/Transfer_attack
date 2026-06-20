# transferattacktInterns

A clean intern-facing repository for a **vanilla transfer-attack** exercise on face verification.

This repo is intentionally a standalone vanilla transfer-attack exercise.

## What is included
- a vanilla-only attack core with 5 implemented baseline attacks
- a small curated subset for quick experiments
- existing baseline results on that subset
- an OPS transfer-attack implementation and result summary

## Implemented baseline attacks
- PGD
- MI-FGSM
- TI-FGSM
- SI-NI-FGSM
- MI-ADMIX-DI-TI

## Verified student-contributed attack
- OPS (Operator-Perturbation-based Stochastic optimization), adapted from *Boosting Adversarial Transferability through Augmentation in Hypothesis Space*, CVPR 2025

## Current official subset baseline
- SI_NI_FGSM: 29.17%
- MI_FGSM: 26.67%
- MI_ADMIX_DI_TI: 24.17%
- TI_FGSM: 20.42%
- PGD: 16.67%

## Current verified student results
- OPS: 40.42% breach rate, 0.2258 mean impact
- OPS improves over the strongest vanilla baseline, SI_NI_FGSM, by 11.25 percentage points on `docs/subset_input_pairs.csv`.
- OPS result files are in `results_ops/`.

## Not included
- additional objective-level modifications from other project branches
- API-specific evaluation code paths

## Current experiment setup
### Attacker (surrogate) models
- Facenet512
- ArcFace
- GhostFaceNet
- VGG-Face

### Victim models
- Facenet512
- ArcFace
- GhostFaceNet
- VGG-Face
- IR152

Victim evaluation excludes self-transfer pairs.

## Small working subset
See:
- `docs/subset_input_pairs.csv`
- `results_baseline/subset_raw_similarities_long.csv`
- `results_baseline/subset_attack_summary.csv`
- `results_baseline/subset_attack_summary_by_goal.csv`
- `results_baseline/subset_attacker_victim_summary.csv`

## Baseline reproducibility note
- The baseline CSV files included in `results_baseline/` are the official reference for this repo.
- These baseline summaries were prepared from a precomputed raw-similarity source and are the values students should use for comparison.
- If you rerun the attack generation pipeline locally, you may observe small differences in breach rate and impact because adversarial sample generation is not fully deterministic across runs and environments.
- In particular, clean similarities are expected to stay essentially unchanged, while adversarial similarities may vary slightly.

## Goal for interns
Implement one new transfer attack that is **not already present in this repo**, adapt it to the face-verification setting, and compare it against the 5 vanilla baselines using breach rate and impact on the provided subset.

## Upstream attack source to inspect
- https://github.com/Trustworthy-AI-Group/TransferAttack

## Recommended starting point
Read:
- `docs/trackA_assignment.md`
- `core/README.md`
- `results_baseline/baseline_notes.md`
- `results_ops/README.md`
- `results_ops/ops_vs_current_baseline_summary.csv`
