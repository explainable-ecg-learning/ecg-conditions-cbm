# ECG-Conditions-CBM Benchmark Summary (`n = 27` runs from `runs/full`)

## 1. PTB-XL Fold 10 (`test`, `sev <= 2` and `0_clean`)

| Run | Task | Concept Set | Model | Macro AUROC ↑ | Micro AUROC ↑ | Macro AUPRC ↑ | Macro F1 ↑ | ECE ↓ | Brier ↓ | 0_clean Macro AUROC ↑ | Concept r ↑ | Excess Δ AUROC | OIS Excess ↓ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rhythm_clinical_12lead_blackbox` | `rhythm` | `clinical_12lead` | `blackbox` | 0.9482 | 0.9908 | 0.4489 | 0.4059 | 0.0273 | 0.0220 | 0.8839 | — | — | — |
| `rhythm_clinical_12lead_cbm_detached` | `rhythm` | `clinical_12lead` | `cbm_detached` | 0.9227 | 0.9870 | 0.3742 | 0.3201 | 0.0491 | 0.0289 | 0.8784 | 0.8597 | 0.0540 | -0.0013 |
| `rhythm_clinical_12lead_cem` | `rhythm` | `clinical_12lead` | `cem` | 0.9496 | 0.9910 | 0.4389 | 0.4325 | 0.0285 | 0.0227 | 0.9088 | 0.7046 | -0.0036 | -0.1253 |
| `rhythm_hybrid_cbm_detached` | `rhythm` | `hybrid` | `cbm_detached` | 0.9365 | 0.9875 | 0.3550 | 0.3604 | 0.0403 | 0.0275 | 0.9212 | 0.8625 | 0.0482 | 0.0015 |
| `rhythm_hybrid_cem` | `rhythm` | `hybrid` | `cem` | 0.9361 | 0.9885 | 0.3855 | 0.3921 | 0.0310 | 0.0255 | 0.8940 | 0.6613 | -0.0081 | -0.1379 |
| `subdiagnostic_clinical_12lead_blackbox` | `subdiagnostic` | `clinical_12lead` | `blackbox` | 0.9107 | 0.9671 | 0.4669 | 0.4555 | 0.0487 | 0.0425 | 0.9328 | — | — | — |
| `subdiagnostic_clinical_12lead_cbm_detached` | `subdiagnostic` | `clinical_12lead` | `cbm_detached` | 0.9132 | 0.9537 | 0.3755 | 0.3910 | 0.0901 | 0.0547 | 0.9222 | 0.8591 | 0.0311 | 0.0029 |
| `subdiagnostic_clinical_12lead_cem` | `subdiagnostic` | `clinical_12lead` | `cem` | 0.9307 | 0.9608 | 0.4601 | 0.4500 | 0.0574 | 0.0464 | 0.9383 | 0.7811 | 0.0000 | -0.0552 |
| `subdiagnostic_hybrid_cbm_detached` | `subdiagnostic` | `hybrid` | `cbm_detached` | 0.9152 | 0.9544 | 0.3901 | 0.3705 | 0.0911 | 0.0542 | 0.9274 | 0.8645 | 0.0245 | -0.0026 |
| `subdiagnostic_hybrid_cem` | `subdiagnostic` | `hybrid` | `cem` | 0.9230 | 0.9677 | 0.4742 | 0.4719 | 0.0404 | 0.0380 | 0.9287 | 0.7903 | -0.0061 | -0.0441 |
| `superdiagnostic_blackbox` | `superdiagnostic` | `clinical_12lead` | `blackbox` | 0.9319 | 0.9386 | 0.8270 | 0.7493 | 0.0719 | 0.0949 | 0.9428 | — | — | — |
| `superdiagnostic_clinical_12lead_cbm_detached` | `superdiagnostic` | `clinical_12lead` | `cbm_detached` | 0.8931 | 0.9047 | 0.7367 | 0.6950 | 0.1175 | 0.1223 | 0.9086 | 0.8587 | 0.0277 | -0.0006 |
| `superdiagnostic_clinical_12lead_cbm_joint` | `superdiagnostic` | `clinical_12lead` | `cbm_joint` | 0.9236 | 0.9152 | 0.8139 | 0.7413 | 0.1483 | 0.1226 | 0.9363 | 0.6855 | 0.0603 | -0.1141 |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | `clinical_12lead` | `cem` | 0.9323 | 0.9410 | 0.8317 | 0.7500 | 0.0547 | 0.0869 | 0.9457 | 0.7435 | -0.0006 | -0.0961 |
| `superdiagnostic_clinical_12lead_multitask` | `superdiagnostic` | `clinical_12lead` | `multitask` | 0.9351 | 0.9415 | 0.8366 | 0.7550 | 0.0718 | 0.0944 | 0.9463 | 0.7656 | — | -0.0749 |
| `superdiagnostic_hybrid_cbm_detached` | `superdiagnostic` | `hybrid` | `cbm_detached` | 0.8998 | 0.9104 | 0.7546 | 0.7022 | 0.1141 | 0.1183 | 0.9141 | 0.8606 | 0.0136 | -0.0068 |
| `superdiagnostic_hybrid_cbm_joint` | `superdiagnostic` | `hybrid` | `cbm_joint` | 0.9286 | 0.9269 | 0.8230 | 0.7495 | 0.1167 | 0.1151 | 0.9414 | 0.6966 | 0.0472 | -0.0872 |
| `superdiagnostic_hybrid_cem` | `superdiagnostic` | `hybrid` | `cem` | 0.9297 | 0.9350 | 0.8224 | 0.7463 | 0.0893 | 0.1038 | 0.9419 | 0.7128 | -0.0097 | -0.0975 |
| `superdiagnostic_hybrid_multitask` | `superdiagnostic` | `hybrid` | `multitask` | 0.9318 | 0.9387 | 0.8270 | 0.7527 | 0.0795 | 0.0982 | 0.9458 | 0.7669 | — | -0.0619 |
| `superdiagnostic_minimal_cbm_detached` | `superdiagnostic` | `minimal` | `cbm_detached` | 0.7072 | 0.7326 | 0.4192 | 0.4852 | 0.2211 | 0.2170 | 0.7108 | 0.9054 | 0.0426 | 0.0310 |
| `superdiagnostic_minimal_cbm_joint` | `superdiagnostic` | `minimal` | `cbm_joint` | 0.8936 | 0.8977 | 0.7170 | 0.7091 | 0.1676 | 0.1422 | 0.9175 | 0.5249 | 0.3282 | -0.0892 |
| `superdiagnostic_minimal_cem` | `superdiagnostic` | `minimal` | `cem` | 0.9320 | 0.9403 | 0.8239 | 0.7510 | 0.0699 | 0.0934 | 0.9466 | 0.8114 | 0.0006 | -0.0365 |
| `superdiagnostic_minimal_multitask` | `superdiagnostic` | `minimal` | `multitask` | 0.9318 | 0.9400 | 0.8236 | 0.7472 | 0.0860 | 0.0970 | 0.9453 | 0.7761 | — | -0.0392 |
| `superdiagnostic_rich_cbm_detached` | `superdiagnostic` | `rich` | `cbm_detached` | 0.8711 | 0.8851 | 0.7017 | 0.6640 | 0.1310 | 0.1359 | 0.8888 | 0.8661 | 0.0262 | 0.0105 |
| `superdiagnostic_rich_cbm_joint` | `superdiagnostic` | `rich` | `cbm_joint` | 0.9248 | 0.9332 | 0.8139 | 0.7490 | 0.0978 | 0.0998 | 0.9406 | 0.7070 | 0.0860 | -0.0582 |
| `superdiagnostic_rich_cem` | `superdiagnostic` | `rich` | `cem` | 0.9312 | 0.9367 | 0.8280 | 0.7500 | 0.0833 | 0.0993 | 0.9432 | 0.7702 | 0.0003 | -0.0402 |
| `superdiagnostic_rich_multitask` | `superdiagnostic` | `rich` | `multitask` | 0.9316 | 0.9372 | 0.8282 | 0.7531 | 0.0837 | 0.0992 | 0.9450 | 0.7560 | — | -0.0453 |

## 2. Zero-Shot OOD Generalization (Georgia · Chapman-Shaoxing · CODE-15%)

| Run | Task | Georgia AUROC / F1 | Chapman AUROC / F1 | CODE-15% AUROC / F1 | Macro Avg AUROC / Concept r |
|---|---|---|---|---|---|
| `rhythm_clinical_12lead_blackbox` | `rhythm` | 0.9010 / 0.3273 | 0.9449 / 0.3835 | 0.9741 / 0.5320 | 0.9400 / — |
| `rhythm_clinical_12lead_cbm_detached` | `rhythm` | 0.8528 / 0.2617 | 0.8857 / 0.3042 | 0.9778 / 0.5806 | 0.9054 / 0.8132 |
| `rhythm_clinical_12lead_cem` | `rhythm` | 0.9112 / 0.3101 | 0.9493 / 0.3707 | 0.9778 / 0.5849 | 0.9461 / 0.6433 |
| `rhythm_hybrid_cbm_detached` | `rhythm` | 0.8525 / 0.2649 | 0.8931 / 0.2874 | 0.9772 / 0.5674 | 0.9076 / 0.8165 |
| `rhythm_hybrid_cem` | `rhythm` | 0.8852 / 0.3085 | 0.9343 / 0.3894 | 0.9834 / 0.6159 | 0.9343 / 0.6018 |
| `subdiagnostic_clinical_12lead_blackbox` | `subdiagnostic` | 0.8554 / 0.3171 | 0.8880 / 0.3186 | 0.9448 / 0.6461 | 0.8961 / — |
| `subdiagnostic_clinical_12lead_cbm_detached` | `subdiagnostic` | 0.8229 / 0.3122 | 0.8872 / 0.2775 | 0.9309 / 0.6605 | 0.8803 / 0.8139 |
| `subdiagnostic_clinical_12lead_cem` | `subdiagnostic` | 0.8293 / 0.3245 | 0.9143 / 0.2936 | 0.9139 / 0.6002 | 0.8858 / 0.7364 |
| `subdiagnostic_hybrid_cbm_detached` | `subdiagnostic` | 0.8390 / 0.2889 | 0.8937 / 0.2634 | 0.9381 / 0.6275 | 0.8903 / 0.8174 |
| `subdiagnostic_hybrid_cem` | `subdiagnostic` | 0.8303 / 0.3157 | 0.9117 / 0.3530 | 0.9408 / 0.6640 | 0.8943 / 0.7454 |
| `superdiagnostic_blackbox` | `superdiagnostic` | 0.8125 / 0.4812 | 0.8995 / 0.2844 | 0.9085 / 0.6455 | 0.8735 / — |
| `superdiagnostic_clinical_12lead_cbm_detached` | `superdiagnostic` | 0.8143 / 0.4889 | 0.8810 / 0.2754 | 0.8988 / 0.6611 | 0.8647 / 0.8139 |
| `superdiagnostic_clinical_12lead_cbm_joint` | `superdiagnostic` | 0.8176 / 0.5062 | 0.8995 / 0.2878 | 0.9081 / 0.5290 | 0.8751 / 0.6372 |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | 0.8334 / 0.5180 | 0.9069 / 0.2888 | 0.8960 / 0.4928 | 0.8788 / 0.6872 |
| `superdiagnostic_clinical_12lead_multitask` | `superdiagnostic` | 0.8387 / 0.5026 | 0.9171 / 0.2931 | 0.9111 / 0.5321 | 0.8890 / 0.7104 |
| `superdiagnostic_hybrid_cbm_detached` | `superdiagnostic` | 0.8278 / 0.4926 | 0.8879 / 0.2814 | 0.9009 / 0.6727 | 0.8722 / 0.8177 |
| `superdiagnostic_hybrid_cbm_joint` | `superdiagnostic` | 0.8277 / 0.5112 | 0.9111 / 0.3046 | 0.9095 / 0.5054 | 0.8828 / 0.6424 |
| `superdiagnostic_hybrid_cem` | `superdiagnostic` | 0.8254 / 0.4974 | 0.9078 / 0.2971 | 0.8986 / 0.5769 | 0.8773 / 0.6545 |
| `superdiagnostic_hybrid_multitask` | `superdiagnostic` | 0.8338 / 0.5040 | 0.9072 / 0.2928 | 0.9066 / 0.5852 | 0.8825 / 0.7116 |
| `superdiagnostic_minimal_cbm_detached` | `superdiagnostic` | 0.6312 / 0.3884 | 0.7243 / 0.1628 | 0.6904 / 0.5169 | 0.6820 / 0.9063 |
| `superdiagnostic_minimal_cbm_joint` | `superdiagnostic` | 0.8074 / 0.4857 | 0.9002 / 0.3005 | 0.8808 / 0.5151 | 0.8628 / 0.5565 |
| `superdiagnostic_minimal_cem` | `superdiagnostic` | 0.8288 / 0.4966 | 0.9112 / 0.3031 | 0.9079 / 0.5590 | 0.8826 / 0.8075 |
| `superdiagnostic_minimal_multitask` | `superdiagnostic` | 0.8321 / 0.5134 | 0.9181 / 0.2946 | 0.9089 / 0.5542 | 0.8864 / 0.7956 |
| `superdiagnostic_rich_cbm_detached` | `superdiagnostic` | 0.7970 / 0.4775 | 0.8715 / 0.2653 | 0.8862 / 0.6921 | 0.8516 / 0.8288 |
| `superdiagnostic_rich_cbm_joint` | `superdiagnostic` | 0.8317 / 0.5114 | 0.9082 / 0.2980 | 0.9031 / 0.6065 | 0.8810 / 0.6719 |
| `superdiagnostic_rich_cem` | `superdiagnostic` | 0.8321 / 0.4987 | 0.9080 / 0.2973 | 0.8978 / 0.5608 | 0.8793 / 0.7317 |
| `superdiagnostic_rich_multitask` | `superdiagnostic` | 0.8330 / 0.5053 | 0.9100 / 0.2946 | 0.9105 / 0.5708 | 0.8845 / 0.7103 |

## 3. CEM Embedding Residual Probe (Controlled for Ground-Truth Concepts)

| Run | Task | Concept Set | Linear AUROC (c_gt → +emb) | Linear Gain | MLP AUROC (c_gt → +emb) | MLP Gain |
|---|---|---|---:|---:|---:|---:|
| `rhythm_clinical_12lead_cem` | `rhythm` | `clinical_12lead` | 0.7603 → 0.8415 | 0.0812 | 0.6165 → 0.8871 | 0.2706 |
| `rhythm_hybrid_cem` | `rhythm` | `hybrid` | 0.7599 → 0.8461 | 0.0862 | 0.5943 → 0.8776 | 0.2833 |
| `subdiagnostic_clinical_12lead_cem` | `subdiagnostic` | `clinical_12lead` | 0.8246 → 0.8661 | 0.0415 | 0.6412 → 0.8685 | 0.2273 |
| `subdiagnostic_hybrid_cem` | `subdiagnostic` | `hybrid` | 0.8265 → 0.8651 | 0.0386 | 0.6616 → 0.8539 | 0.1923 |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | `clinical_12lead` | 0.8716 → 0.9208 | 0.0492 | 0.8523 → 0.9276 | 0.0753 |
| `superdiagnostic_hybrid_cem` | `superdiagnostic` | `hybrid` | 0.8872 → 0.9274 | 0.0402 | 0.8717 → 0.9294 | 0.0577 |
| `superdiagnostic_minimal_cem` | `superdiagnostic` | `minimal` | 0.6842 → 0.9295 | 0.2453 | 0.6521 → 0.9276 | 0.2755 |
| `superdiagnostic_rich_cem` | `superdiagnostic` | `rich` | 0.8535 → 0.9233 | 0.0698 | 0.8146 → 0.9262 | 0.1116 |
