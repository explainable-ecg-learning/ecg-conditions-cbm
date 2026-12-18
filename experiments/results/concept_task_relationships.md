# Concept-Task Relationship & 11-Group LOGO Analysis (`clinical_12lead` x `superdiagnostic`)

Fitted strictly on PTB-XL Train (Folds 1-8) with circular `(sin theta, cos theta)` expansion for axes, and evaluated on PTB-XL Fold 10 and zero-shot OOD cohorts.

## 1. Schema Tier Predictive Power (Linear LogisticRegression, Train Folds 1-8 -> Fold 10 & OOD)

| Schema Tier | #C | PTB-XL Fold-10 Macro AUROC | NORM | MI | STTC | CD | HYP | OOD Macro Avg AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `minimal` | 12 | 0.6926 | 0.7543 | 0.6357 | 0.7404 | 0.6830 | 0.6497 | 0.6902 |
| `rich` | 38 | 0.8647 | 0.8964 | 0.8165 | 0.8897 | 0.8624 | 0.8586 | 0.8337 |
| `clinical_12lead` | 60 | 0.8843 | 0.9131 | 0.8596 | 0.8956 | 0.8780 | 0.8749 | 0.8535 |

## 2. 11-Group Standalone vs. Leave-One-Group-Out (LOGO) Drops

| Physiological Group | #C | Standalone Fold-10 AUROC | Standalone OOD AUROC | LOGO Fold-10 AUROC Drop | LOGO OOD AUROC Drop | Max Per-Class Drop |
|---|---:|---:|---:|---:|---:|---|
| 1. Wave Presence | 6 | 0.6068 | 0.5955 | +0.0000 | -0.0010 | MI (-0.0007) |
| 2. Wave Durations | 6 | 0.6655 | 0.6532 | +0.0025 | +0.0027 | CD (+0.0055) |
| 3. Intervals | 6 | 0.6506 | 0.6671 | +0.0029 | +0.0080 | CD (+0.0082) |
| 4. Lead-II & U Amps | 6 | 0.7972 | 0.7696 | +0.0028 | -0.0005 | CD (+0.0073) |
| 5. Precordial Voltages | 6 | 0.8064 | 0.7564 | +0.0040 | +0.0070 | HYP (+0.0069) |
| 6. Axes & Repolarization | 5 | 0.7766 | 0.7391 | +0.0015 | +0.0025 | HYP (+0.0061) |
| 7. Rhythm & HRV | 3 | 0.6230 | 0.6019 | +0.0007 | -0.0003 | MI (+0.0009) |
| 8. Territorial ST / T | 6 | 0.7863 | 0.7275 | +0.0024 | +0.0008 | NORM (+0.0054) |
| 9. Infarct Q-Waves | 6 | 0.6688 | 0.6234 | +0.0074 | +0.0110 | MI (+0.0278) |
| 10. Conduction & Hypertrophy | 7 | 0.7395 | 0.7187 | +0.0034 | +0.0078 | HYP (+0.0068) |
| 11. Arrhythmia & Voltage | 3 | 0.6259 | 0.5995 | +0.0011 | -0.0039 | CD (+0.0037) |

## 3. Cross-Cohort OOD Biomarker Profile Consistency (vs. PTB-XL Fold 10)

| OOD Cohort | Macro Profile r | Macro Sign Agreement |
|---|---:|---:|
| `ood_georgia_ecg` | 0.8014 | 0.8102 |
| `ood_chapman_shaoxing` | 0.8647 | 0.8559 |
| `ood_code15` | 0.8927 | 0.8390 |

## 4. Trained Linear CBM Weight Alignment vs. Ground-Truth LogisticRegression

| Run | Model | SR | Mean Spearman rho vs. GT | Mean Cosine vs. GT |
|---|---|---:|---:|---:|
| `superdiagnostic_clinical_12lead_cbm_independent` | `cbm_independent` | 100 Hz | 0.8671 | 0.8944 |
| `superdiagnostic_clinical_12lead_cbm_independent_500hz` | `cbm_independent` | 500 Hz | 0.8928 | 0.9175 |
| `superdiagnostic_clinical_12lead_cbm_joint` | `cbm_joint` | 100 Hz | 0.5361 | 0.5071 |
| `superdiagnostic_clinical_12lead_cbm_joint_500hz` | `cbm_joint` | 500 Hz | 0.6496 | 0.6642 |
| `superdiagnostic_clinical_12lead_cbm_sequential` | `cbm_sequential` | 100 Hz | 0.7410 | 0.7430 |
| `superdiagnostic_clinical_12lead_cbm_sequential_500hz` | `cbm_sequential` | 500 Hz | 0.7168 | 0.7286 |

## 5. Pairwise Model Weight Consistency (`cbm_independent` vs. `cbm_sequential` & `100` vs. `500 Hz`)

| Pair | Run A | Run B | Mean Cosine | Mean Spearman rho |
|---|---|---|---:|---:|
| Ind vs Seq (100 Hz) | `superdiagnostic_clinical_12lead_cbm_independent` | `superdiagnostic_clinical_12lead_cbm_sequential` | 0.8774 | 0.8842 |
| Ind vs Seq (500 Hz) | `superdiagnostic_clinical_12lead_cbm_independent_500hz` | `superdiagnostic_clinical_12lead_cbm_sequential_500hz` | 0.8274 | 0.8178 |
| Sequential 100 vs 500 Hz | `superdiagnostic_clinical_12lead_cbm_sequential` | `superdiagnostic_clinical_12lead_cbm_sequential_500hz` | 0.9389 | 0.9150 |
| Independent 100 vs 500 Hz | `superdiagnostic_clinical_12lead_cbm_independent` | `superdiagnostic_clinical_12lead_cbm_independent_500hz` | 0.9830 | 0.9616 |
| Joint 100 vs 500 Hz | `superdiagnostic_clinical_12lead_cbm_joint` | `superdiagnostic_clinical_12lead_cbm_joint_500hz` | 0.7853 | 0.7468 |
