# Zero-Leakage Concept Pruning & Minimum Concept Set Discovery

Selection uses strictly PTB-XL `train` (folds 1–8) and `val` (fold 9) over frozen Stage-1 `cbm_sequential` concepts; Fold 10 (`test`) and `117,857` OOD records are evaluated strictly post-selection.

## 1. Minimum Concept Sets (`Δ ≤ 0.010` and `Δ ≤ 0.020` on `val` Macro AUROC)

| Run | Task | Full `K` | Full Fold-10 AUROC | Min `k*` (`Δ≤0.01`) | Method | Reduction | `k*` Fold-10 AUROC (`0_clean`) | `k*` OOD AUROC (vs Full) | Min `k*` (`Δ≤0.02`) | `k*` (`Δ≤0.02`) Fold-10 AUROC |
|---|---|---:|---:|---:|---|---:|---|---|---:|---:|
| `superdiagnostic_clinical_12lead_cbm_sequential` | `superdiagnostic` | 60 | 0.8946 | **23** | `greedy_forward` | 61.7% | 0.8840 (0.8977) | 0.8689 (0.8701) | **15** | 0.8779 |
| `superdiagnostic_hybrid_cbm_sequential` | `superdiagnostic` | 87 | 0.8972 | **25** | `group_lasso` | 71.3% | 0.8886 (0.9060) | 0.8574 (0.8717) | **15** | 0.8757 |
| `subdiagnostic_clinical_12lead_cbm_sequential` | `subdiagnostic` | 60 | 0.9093 | **24** | `greedy_forward` | 60.0% | 0.8979 (0.9140) | 0.8728 (0.8768) | **19** | 0.8856 |
| `subdiagnostic_hybrid_cbm_sequential` | `subdiagnostic` | 87 | 0.9155 | **18** | `greedy_forward` | 79.3% | 0.8831 (0.9004) | 0.8719 (0.8796) | **13** | 0.8648 |
| `rhythm_clinical_12lead_cbm_sequential` | `rhythm` | 60 | 0.9217 | **4** | `greedy_forward` | 93.3% | 0.9167 (0.9077) | 0.8909 (0.9075) | **4** | 0.9167 |
| `rhythm_hybrid_cbm_sequential` | `rhythm` | 75 | 0.9356 | **4** | `greedy_forward` | 94.7% | 0.9237 (0.9063) | 0.8944 (0.9141) | **4** | 0.9237 |

## 2. Discovered Minimum Concept Lists (`Δ ≤ 0.010`)

- **`superdiagnostic_clinical_12lead_cbm_sequential`** (`23/60` via `greedy_forward`, Fold-10 AUROC `0.8840`): `T_amp_lat`, `QRS_net_V6`, `QRS_axis_deg`, `Q_amp_inf`, `Q_R_ratio_ant`, `R_S_ratio_V1`, `Cornell_voltage`, `QRS_rms_limb`, `S_dur`, `P_term_V1`, `T_amp_II`, `RMSSD_ms`, `U_dur`, `PR_dur`, `QRS_dur`, `P_dur`, `Q_R_ratio_lat`, `R_amp_V5`, `R_amp_aVL`, `R_amp_II`, `T_amp_V2`, `Q_R_ratio_inf`, `Sokolow_Lyon`
- **`superdiagnostic_hybrid_cbm_sequential`** (`25/87` via `group_lasso`, Fold-10 AUROC `0.8886`): `R_dur`, `PR_dur`, `R_amp_II`, `S_amp_II`, `T_amp_II`, `R_amp_V5`, `Sokolow_Lyon`, `Cornell_voltage`, `T_amp_V2`, `T_amp_V5`, `QRS_T_angle_deg`, `HR_bpm`, `RMSSD_ms`, `ST_dev_lat`, `ST_dev_max_abs`, `T_amp_lat`, `Q_amp_inf`, `Q_R_ratio_inf`, `Q_R_ratio_ant`, `R_S_ratio_V1`, `S_amp_V6`, `R_amp_aVL`, `P_term_V1`, `QRS_rms_limb`, `SCP_ABQRS`
- **`subdiagnostic_clinical_12lead_cbm_sequential`** (`24/60` via `greedy_forward`, Fold-10 AUROC `0.8979`): `QRS_T_angle_deg`, `S_amp_V1`, `T_amp_II`, `Q_amp_lat`, `Q_R_ratio_inf`, `P_term_V1`, `R_amp_V5`, `Q_R_ratio_ant`, `R_amp_V1`, `S_amp_V6`, `PR_dur`, `R_dur`, `U_dur`, `T_amp_V5`, `S_amp_II`, `Q_amp_inf`, `P_amp_II`, `T_amp_V2`, `R_amp_aVL`, `T_amp_inf`, `Q_present`, `R_amp_II`, `ST_dev_lat`, `QTc_Bazett`
- **`subdiagnostic_hybrid_cbm_sequential`** (`18/87` via `greedy_forward`, Fold-10 AUROC `0.8831`): `QRS_T_angle_deg`, `Sokolow_Lyon`, `T_amp_lat`, `R_amp_V1`, `Q_R_ratio_inf`, `P_term_V1`, `Q_amp_lat`, `PR_dur`, `T_amp_II`, `Q_R_ratio_ant`, `Cornell_voltage`, `S_amp_V6`, `T_present`, `Q_amp_II`, `R_amp_II`, `T_amp_V2`, `HR_bpm`, `QRS_dur`
- **`rhythm_clinical_12lead_cbm_sequential`** (`4/60` via `greedy_forward`, Fold-10 AUROC `0.9167`): `U_dur`, `RMSSD_ms`, `HR_bpm`, `P_amp_II`
- **`rhythm_hybrid_cbm_sequential`** (`4/75` via `greedy_forward`, Fold-10 AUROC `0.9237`): `U_dur`, `RMSSD_ms`, `HR_bpm`, `P_amp_II`
