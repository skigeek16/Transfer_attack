# Assignment 4 Results Note: OPS Transfer Attack

## Attack selected
- **Method:** OPS (Operator-Perturbation-based Stochastic optimization)
- **Paper:** *Boosting Adversarial Transferability through Augmentation in Hypothesis Space*, CVPR 2025
- **Source family:** Trustworthy-AI-Group TransferAttack implementation
- **Implementation file:** `core/transfer_attack_core.py`

## Integration checklist
- Added `OPS` to `ALL_ATTACKS`
- Added `OPS: ops_path` to `ATTACK_COLS`
- Implemented OPS in `core/transfer_attack_core.py`
- Routed OPS through `run_attack(...)`
- Did not modify notebooks, scripts, subset files, thresholds, or evaluation logic

## Evaluation setup
- Input subset: `docs/subset_input_pairs.csv`
- Attackers: Facenet512, ArcFace, GhostFaceNet, VGG-Face
- Victims: Facenet512, ArcFace, GhostFaceNet, VGG-Face, IR152
- Self-transfer pairs excluded
- Total evaluated rows: 480
- GPU run: Modal H100 for TensorFlow attacker/victim generation and evaluation
- IR152 evaluation: local PyTorch/MPS using the generated adversarial images

## Overall result
| Attack | Rows | Breach rate | Mean impact |
|---|---:|---:|---:|
| OPS | 480 | 40.42% | 0.2258 |
| SI_NI_FGSM | 480 | 29.17% | 0.1755 |
| MI_FGSM | 480 | 26.67% | 0.1643 |
| MI_ADMIX_DI_TI | 480 | 24.17% | 0.1535 |
| TI_FGSM | 480 | 20.42% | 0.1313 |
| PGD | 480 | 16.67% | 0.1003 |

## By attack goal
| Goal | Rows | Breach rate | Mean impact |
|---|---:|---:|---:|
| Dodging | 240 | 52.08% | 0.2946 |
| Impersonation | 240 | 28.75% | 0.1571 |

## Notes
OPS improves over the strongest official vanilla baseline, SI_NI_FGSM, by **11.25 percentage points** overall. The strongest gain is in dodging, where stochastic operator/perturbation sampling improves cross-model transferability.

## Reproducibility
The attack implementation change is limited to `core/transfer_attack_core.py`. The run used the OPS code with fixed external seeds in the evaluation driver. Generated CSV summaries are stored in this `results_ops/` folder.
