# Zero-Leakage Concept Pruning & Minimum Concept Set Discovery

Selection uses strictly PTB-XL `train` (folds 1–8) and `val` (fold 9) over frozen Stage-1 `cbm_detached` concepts; Fold 10 (`test`) and `117,857` OOD records are evaluated strictly post-selection.

## 1. Minimum Concept Sets (`Δ ≤ 0.010` and `Δ ≤ 0.020` on `val` Macro AUROC)

| Run | Task | Full `K` | Full Fold-10 AUROC | Min `k*` (`Δ≤0.01`) | Method | Reduction | `k*` Fold-10 AUROC (`0_clean`) | `k*` OOD AUROC (vs Full) | Min `k*` (`Δ≤0.02`) | `k*` (`Δ≤0.02`) Fold-10 AUROC |
|---|---|---:|---:|---:|---|---:|---|---|---:|---:|
| `superdiagnostic_clinical_12lead_cbm_detached` | `superdiagnostic` | 60 | 0.8929 | **19** | `greedy_forward` | 68.3% | 0.8816 (0.8964) | 0.8580 (0.8652) | **14** | 0.8743 |
| `superdiagnostic_hybrid_cbm_detached` | `superdiagnostic` | 87 | 0.8984 | **20** | `greedy_forward` | 77.0% | 0.8843 (0.8975) | 0.8619 (0.8713) | **14** | 0.8762 |
| `subdiagnostic_clinical_12lead_cbm_detached` | `subdiagnostic` | 60 | 0.9144 | **19** | `greedy_forward` | 68.3% | 0.8912 (0.9056) | 0.8676 (0.8776) | **14** | 0.8751 |
| `subdiagnostic_hybrid_cbm_detached` | `subdiagnostic` | 87 | 0.9172 | **20** | `greedy_forward` | 77.0% | 0.8935 (0.9092) | 0.8821 (0.8872) | **14** | 0.8740 |
| `rhythm_clinical_12lead_cbm_detached` | `rhythm` | 60 | 0.9294 | **3** | `greedy_forward` | 95.0% | 0.9225 (0.9097) | 0.8998 (0.9076) | **3** | 0.9225 |
| `rhythm_hybrid_cbm_detached` | `rhythm` | 75 | 0.9365 | **3** | `greedy_forward` | 96.0% | 0.9179 (0.9061) | 0.8961 (0.9030) | **3** | 0.9179 |

## 2. Discovered Minimum Concept Lists (`Δ ≤ 0.010`)

- **`superdiagnostic_clinical_12lead_cbm_detached`** (`19/60` via `greedy_forward`, Fold-10 AUROC `0.8816`): `T_amp_lat`, `QRS_net_V6`, `QRS_T_angle_deg`, `Q_amp_inf`, `Q_R_ratio_ant`, `R_S_ratio_V1`, `Cornell_voltage`, `QRS_rms_limb`, `S_dur`, `T_amp_II`, `U_dur`, `R_amp_II`, `Sokolow_Lyon`, `T_amp_V2`, `P_amp_II`, `R_dur`, `Q_R_ratio_lat`, `R_amp_aVL`, `R_amp_V5`
- **`superdiagnostic_hybrid_cbm_detached`** (`20/87` via `greedy_forward`, Fold-10 AUROC `0.8843`): `T_amp_lat`, `QRS_net_V6`, `S_amp_II`, `SCP_ABQRS`, `R_S_ratio_V1`, `Cornell_voltage`, `Q_R_ratio_ant`, `Q_R_ratio_inf`, `QRS_rms_limb`, `R_dur`, `PR_dur`, `T_amp_II`, `P_term_V1`, `R_amp_V5`, `T_amp_V2`, `QRS_T_angle_deg`, `R_amp_II`, `Q_R_ratio_lat`, `R_amp_aVL`, `Q_amp_inf`
- **`subdiagnostic_clinical_12lead_cbm_detached`** (`19/60` via `greedy_forward`, Fold-10 AUROC `0.8912`): `QRS_T_angle_deg`, `S_amp_V1`, `T_amp_II`, `Q_amp_lat`, `Q_amp_II`, `QRS_net_V6`, `P_amp_II`, `R_amp_aVL`, `R_amp_V1`, `Q_R_ratio_ant`, `ST_dev_lat`, `R_dur`, `R_amp_II`, `PR_dur`, `S_amp_II`, `HR_bpm`, `QRS_dur`, `ST_dur`, `T_amp_lat`
- **`subdiagnostic_hybrid_cbm_detached`** (`20/87` via `greedy_forward`, Fold-10 AUROC `0.8935`): `QRS_T_angle_deg`, `S_amp_V1`, `T_amp_II`, `Q_amp_lat`, `Q_R_ratio_inf`, `QRS_net_V6`, `P_amp_II`, `R_amp_V1`, `PR_dur`, `Q_R_ratio_ant`, `R_dur`, `S_amp_V6`, `T_present`, `R_amp_II`, `T_amp_V5`, `Q_amp_II`, `HR_bpm`, `R_amp_aVL`, `QRS_dur`, `P_dur`
- **`rhythm_clinical_12lead_cbm_detached`** (`3/60` via `greedy_forward`, Fold-10 AUROC `0.9225`): `HR_bpm`, `RMSSD_ms`, `P_amp_II`
- **`rhythm_hybrid_cbm_detached`** (`3/75` via `greedy_forward`, Fold-10 AUROC `0.9179`): `HR_bpm`, `RMSSD_ms`, `P_amp_II`
