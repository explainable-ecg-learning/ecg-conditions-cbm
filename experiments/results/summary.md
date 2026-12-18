# ECG-Conditions-CBM Benchmark Summary (`n = 45` runs from `runs/full`)

## 1. PTB-XL Fold 10 (`test`, `sev <= 2` and `0_clean`)

| Run | Task | Concept Set | Model | Macro AUROC ↑ | Micro AUROC ↑ | Macro AUPRC ↑ | Macro F1 ↑ | ECE ↓ | Brier ↓ | 0_clean Macro AUROC ↑ | Concept r ↑ | Excess Δ AUROC | OIS Excess ↓ |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `rhythm_clinical_12lead_blackbox` | `rhythm` | `clinical_12lead` | `blackbox` | 0.9482 | 0.9908 | 0.4489 | 0.4059 | 0.0273 | 0.0220 | 0.8839 | — | — | — |
| `rhythm_clinical_12lead_cbm_independent` | `rhythm` | `clinical_12lead` | `cbm_independent` | 0.8787 | 0.9869 | 0.3266 | 0.3170 | 0.0532 | 0.0280 | 0.9111 | 0.8527 | 0.0063 | -0.0030 |
| `rhythm_clinical_12lead_cbm_sequential` | `rhythm` | `clinical_12lead` | `cbm_sequential` | 0.9109 | 0.9858 | 0.3662 | 0.3545 | 0.0502 | 0.0293 | 0.9177 | 0.8527 | 0.0765 | -0.0030 |
| `rhythm_clinical_12lead_cbm_sequential_500hz` | `rhythm` | `clinical_12lead` | `cbm_sequential` | 0.9133 | 0.9862 | 0.3154 | 0.3412 | 0.0419 | 0.0288 | 0.9017 | 0.8673 | 0.0347 | 0.0014 |
| `rhythm_clinical_12lead_cem` | `rhythm` | `clinical_12lead` | `cem` | 0.9460 | 0.9922 | 0.3919 | 0.3940 | 0.0272 | 0.0212 | 0.9239 | 0.7114 | -0.0055 | -0.1234 |
| `rhythm_clinical_12lead_cem_500hz` | `rhythm` | `clinical_12lead` | `cem` | 0.9353 | 0.9923 | 0.4566 | 0.4395 | 0.0201 | 0.0180 | 0.8960 | 0.7730 | -0.0047 | -0.0676 |
| `rhythm_hybrid_cbm_independent` | `rhythm` | `hybrid` | `cbm_independent` | 0.8919 | 0.9871 | 0.3577 | 0.3233 | 0.0534 | 0.0287 | 0.9232 | 0.8553 | 0.0282 | -0.0042 |
| `rhythm_hybrid_cbm_sequential` | `rhythm` | `hybrid` | `cbm_sequential` | 0.9241 | 0.9865 | 0.3771 | 0.3303 | 0.0501 | 0.0294 | 0.9246 | 0.8553 | 0.0682 | -0.0042 |
| `rhythm_hybrid_cem` | `rhythm` | `hybrid` | `cem` | 0.9449 | 0.9919 | 0.4637 | 0.4273 | 0.0348 | 0.0238 | 0.8884 | 0.7079 | -0.0034 | -0.1046 |
| `subdiagnostic_clinical_12lead_blackbox` | `subdiagnostic` | `clinical_12lead` | `blackbox` | 0.9107 | 0.9671 | 0.4669 | 0.4555 | 0.0487 | 0.0425 | 0.9328 | — | — | — |
| `subdiagnostic_clinical_12lead_cbm_independent` | `subdiagnostic` | `clinical_12lead` | `cbm_independent` | 0.8923 | 0.9482 | 0.3519 | 0.3532 | 0.1073 | 0.0563 | 0.9132 | 0.8570 | 0.0140 | -0.0031 |
| `subdiagnostic_clinical_12lead_cbm_sequential` | `subdiagnostic` | `clinical_12lead` | `cbm_sequential` | 0.9088 | 0.9536 | 0.3776 | 0.3746 | 0.0898 | 0.0547 | 0.9220 | 0.8570 | 0.0269 | -0.0031 |
| `subdiagnostic_clinical_12lead_cbm_sequential_500hz` | `subdiagnostic` | `clinical_12lead` | `cbm_sequential` | 0.9098 | 0.9525 | 0.3784 | 0.3969 | 0.0932 | 0.0561 | 0.9231 | 0.8680 | 0.0217 | 0.0066 |
| `subdiagnostic_clinical_12lead_cem` | `subdiagnostic` | `clinical_12lead` | `cem` | 0.9299 | 0.9660 | 0.4539 | 0.4501 | 0.0677 | 0.0484 | 0.9360 | 0.7743 | -0.0005 | -0.0662 |
| `subdiagnostic_clinical_12lead_cem_500hz` | `subdiagnostic` | `clinical_12lead` | `cem` | 0.9249 | 0.9654 | 0.4640 | 0.4508 | 0.0537 | 0.0439 | 0.9358 | 0.7989 | 0.0049 | -0.0439 |
| `subdiagnostic_hybrid_cbm_independent` | `subdiagnostic` | `hybrid` | `cbm_independent` | 0.9036 | 0.9519 | 0.3644 | 0.3743 | 0.0923 | 0.0523 | 0.9201 | 0.8557 | -0.0010 | -0.0094 |
| `subdiagnostic_hybrid_cbm_sequential` | `subdiagnostic` | `hybrid` | `cbm_sequential` | 0.9100 | 0.9539 | 0.3725 | 0.3722 | 0.0937 | 0.0545 | 0.9226 | 0.8557 | 0.0183 | -0.0094 |
| `subdiagnostic_hybrid_cem` | `subdiagnostic` | `hybrid` | `cem` | 0.9218 | 0.9649 | 0.4690 | 0.4659 | 0.0634 | 0.0480 | 0.9288 | 0.7576 | -0.0041 | -0.0656 |
| `superdiagnostic_blackbox` | `superdiagnostic` | `clinical_12lead` | `blackbox` | 0.9319 | 0.9386 | 0.8270 | 0.7493 | 0.0719 | 0.0949 | 0.9428 | — | — | — |
| `superdiagnostic_clinical_12lead_blackbox_500hz` | `superdiagnostic` | `clinical_12lead` | `blackbox` | 0.9379 | 0.9409 | 0.8374 | 0.7607 | 0.0936 | 0.1010 | 0.9486 | — | — | — |
| `superdiagnostic_clinical_12lead_cbm_independent` | `superdiagnostic` | `clinical_12lead` | `cbm_independent` | 0.8903 | 0.9043 | 0.7304 | 0.6954 | 0.1202 | 0.1222 | 0.9044 | 0.8536 | 0.0059 | -0.0070 |
| `superdiagnostic_clinical_12lead_cbm_independent_500hz` | `superdiagnostic` | `clinical_12lead` | `cbm_independent` | 0.8897 | 0.9035 | 0.7291 | 0.6935 | 0.1222 | 0.1232 | 0.9042 | 0.8579 | 0.0053 | 0.0024 |
| `superdiagnostic_clinical_12lead_cbm_joint` | `superdiagnostic` | `clinical_12lead` | `cbm_joint` | 0.9263 | 0.9339 | 0.8185 | 0.7482 | 0.1002 | 0.1025 | 0.9411 | 0.7109 | 0.0622 | -0.1005 |
| `superdiagnostic_clinical_12lead_cbm_joint_500hz` | `superdiagnostic` | `clinical_12lead` | `cbm_joint` | 0.9332 | 0.9402 | 0.8305 | 0.7600 | 0.0763 | 0.0932 | 0.9433 | 0.7323 | 0.0562 | -0.0914 |
| `superdiagnostic_clinical_12lead_cbm_sequential` | `superdiagnostic` | `clinical_12lead` | `cbm_sequential` | 0.8945 | 0.9063 | 0.7390 | 0.6961 | 0.1177 | 0.1218 | 0.9092 | 0.8536 | 0.0281 | -0.0070 |
| `superdiagnostic_clinical_12lead_cbm_sequential_500hz` | `superdiagnostic` | `clinical_12lead` | `cbm_sequential` | 0.8943 | 0.9060 | 0.7418 | 0.6990 | 0.1176 | 0.1220 | 0.9094 | 0.8579 | 0.0346 | 0.0024 |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | `clinical_12lead` | `cem` | 0.9283 | 0.9350 | 0.8256 | 0.7531 | 0.0885 | 0.1011 | 0.9420 | 0.7430 | -0.0009 | -0.1003 |
| `superdiagnostic_clinical_12lead_cem_500hz` | `superdiagnostic` | `clinical_12lead` | `cem` | 0.9336 | 0.9413 | 0.8315 | 0.7545 | 0.0869 | 0.0967 | 0.9454 | 0.7214 | 0.0000 | -0.1257 |
| `superdiagnostic_clinical_12lead_multitask` | `superdiagnostic` | `clinical_12lead` | `multitask` | 0.9311 | 0.9320 | 0.8261 | 0.7495 | 0.0873 | 0.1032 | 0.9460 | 0.7476 | — | -0.0986 |
| `superdiagnostic_clinical_12lead_multitask_500hz` | `superdiagnostic` | `clinical_12lead` | `multitask` | 0.9343 | 0.9412 | 0.8334 | 0.7518 | 0.0790 | 0.0962 | 0.9457 | 0.7639 | — | -0.0837 |
| `superdiagnostic_hybrid_cbm_independent` | `superdiagnostic` | `hybrid` | `cbm_independent` | 0.8943 | 0.9070 | 0.7383 | 0.6923 | 0.1140 | 0.1190 | 0.9089 | 0.8537 | -0.0095 | -0.0123 |
| `superdiagnostic_hybrid_cbm_joint` | `superdiagnostic` | `hybrid` | `cbm_joint` | 0.9282 | 0.9380 | 0.8185 | 0.7514 | 0.0574 | 0.0895 | 0.9400 | 0.7005 | 0.0456 | -0.0844 |
| `superdiagnostic_hybrid_cbm_sequential` | `superdiagnostic` | `hybrid` | `cbm_sequential` | 0.8983 | 0.9096 | 0.7475 | 0.7012 | 0.1133 | 0.1185 | 0.9138 | 0.8537 | 0.0108 | -0.0123 |
| `superdiagnostic_hybrid_cem` | `superdiagnostic` | `hybrid` | `cem` | 0.9328 | 0.9377 | 0.8304 | 0.7510 | 0.0873 | 0.0995 | 0.9461 | 0.7321 | -0.0091 | -0.0852 |
| `superdiagnostic_hybrid_multitask` | `superdiagnostic` | `hybrid` | `multitask` | 0.9337 | 0.9419 | 0.8359 | 0.7497 | 0.0702 | 0.0921 | 0.9456 | 0.7284 | — | -0.0903 |
| `superdiagnostic_minimal_cbm_independent` | `superdiagnostic` | `minimal` | `cbm_independent` | 0.7123 | 0.7366 | 0.4224 | 0.4803 | 0.2301 | 0.2199 | 0.7211 | 0.8898 | 0.0363 | 0.0302 |
| `superdiagnostic_minimal_cbm_joint` | `superdiagnostic` | `minimal` | `cbm_joint` | 0.8900 | 0.9017 | 0.7296 | 0.7089 | 0.1456 | 0.1327 | 0.9124 | 0.5154 | 0.3213 | -0.1064 |
| `superdiagnostic_minimal_cbm_sequential` | `superdiagnostic` | `minimal` | `cbm_sequential` | 0.7090 | 0.7369 | 0.4219 | 0.4906 | 0.2230 | 0.2156 | 0.7172 | 0.8898 | 0.0569 | 0.0302 |
| `superdiagnostic_minimal_cem` | `superdiagnostic` | `minimal` | `cem` | 0.9300 | 0.9306 | 0.8199 | 0.7527 | 0.0911 | 0.1072 | 0.9427 | 0.7361 | 0.0004 | -0.0435 |
| `superdiagnostic_minimal_multitask` | `superdiagnostic` | `minimal` | `multitask` | 0.9310 | 0.9397 | 0.8255 | 0.7451 | 0.0802 | 0.0966 | 0.9452 | 0.7394 | — | -0.0466 |
| `superdiagnostic_rich_cbm_independent` | `superdiagnostic` | `rich` | `cbm_independent` | 0.8677 | 0.8839 | 0.6918 | 0.6608 | 0.1386 | 0.1374 | 0.8831 | 0.8612 | 0.0044 | -0.0066 |
| `superdiagnostic_rich_cbm_joint` | `superdiagnostic` | `rich` | `cbm_joint` | 0.9227 | 0.9312 | 0.8111 | 0.7394 | 0.0988 | 0.1015 | 0.9376 | 0.6956 | 0.0900 | -0.0748 |
| `superdiagnostic_rich_cbm_sequential` | `superdiagnostic` | `rich` | `cbm_sequential` | 0.8704 | 0.8855 | 0.7002 | 0.6678 | 0.1313 | 0.1354 | 0.8863 | 0.8612 | 0.0201 | -0.0066 |
| `superdiagnostic_rich_cem` | `superdiagnostic` | `rich` | `cem` | 0.9304 | 0.9399 | 0.8255 | 0.7484 | 0.0638 | 0.0904 | 0.9450 | 0.7489 | -0.0002 | -0.0593 |
| `superdiagnostic_rich_multitask` | `superdiagnostic` | `rich` | `multitask` | 0.9307 | 0.9388 | 0.8266 | 0.7467 | 0.0776 | 0.0970 | 0.9443 | 0.7628 | — | -0.0516 |

## 2. Zero-Shot OOD Generalization (Georgia · Chapman-Shaoxing · CODE-15%)

| Run | Task | Georgia AUROC / F1 | Chapman AUROC / F1 | CODE-15% AUROC / F1 | Macro Avg AUROC / Concept r |
|---|---|---|---|---|---|
| `rhythm_clinical_12lead_blackbox` | `rhythm` | 0.9010 / 0.3273 | 0.9449 / 0.3835 | 0.9741 / 0.5320 | 0.9400 / — |
| `rhythm_clinical_12lead_cbm_independent` | `rhythm` | 0.8554 / 0.2506 | 0.8707 / 0.2911 | 0.9759 / 0.5695 | 0.9007 / 0.8069 |
| `rhythm_clinical_12lead_cbm_sequential` | `rhythm` | 0.8623 / 0.2559 | 0.8868 / 0.2804 | 0.9765 / 0.5779 | 0.9085 / 0.8069 |
| `rhythm_clinical_12lead_cbm_sequential_500hz` | `rhythm` | 0.8647 / 0.2576 | 0.8977 / 0.2885 | 0.9763 / 0.6398 | 0.9129 / 0.8241 |
| `rhythm_clinical_12lead_cem` | `rhythm` | 0.9059 / 0.3048 | 0.9222 / 0.3528 | 0.9913 / 0.7073 | 0.9398 / 0.6566 |
| `rhythm_clinical_12lead_cem_500hz` | `rhythm` | 0.9104 / 0.3230 | 0.9499 / 0.3839 | 0.9921 / 0.7692 | 0.9508 / 0.7174 |
| `rhythm_hybrid_cbm_independent` | `rhythm` | 0.8611 / 0.2500 | 0.8781 / 0.2635 | 0.9711 / 0.5289 | 0.9034 / 0.8102 |
| `rhythm_hybrid_cbm_sequential` | `rhythm` | 0.8680 / 0.2586 | 0.8915 / 0.2683 | 0.9734 / 0.5281 | 0.9110 / 0.8102 |
| `rhythm_hybrid_cem` | `rhythm` | 0.9209 / 0.2799 | 0.9602 / 0.3386 | 0.9922 / 0.7384 | 0.9578 / 0.6552 |
| `subdiagnostic_clinical_12lead_blackbox` | `subdiagnostic` | 0.8554 / 0.3171 | 0.8880 / 0.3186 | 0.9448 / 0.6461 | 0.8961 / — |
| `subdiagnostic_clinical_12lead_cbm_independent` | `subdiagnostic` | 0.8248 / 0.2925 | 0.8834 / 0.2430 | 0.9144 / 0.6212 | 0.8742 / 0.8135 |
| `subdiagnostic_clinical_12lead_cbm_sequential` | `subdiagnostic` | 0.8332 / 0.2890 | 0.8783 / 0.2484 | 0.9261 / 0.6117 | 0.8792 / 0.8135 |
| `subdiagnostic_clinical_12lead_cbm_sequential_500hz` | `subdiagnostic` | 0.8367 / 0.2935 | 0.8940 / 0.2750 | 0.9418 / 0.6308 | 0.8908 / 0.8225 |
| `subdiagnostic_clinical_12lead_cem` | `subdiagnostic` | 0.8439 / 0.3181 | 0.9051 / 0.3448 | 0.9337 / 0.6391 | 0.8942 / 0.7335 |
| `subdiagnostic_clinical_12lead_cem_500hz` | `subdiagnostic` | 0.8136 / 0.3232 | 0.8900 / 0.3330 | 0.9443 / 0.6149 | 0.8826 / 0.7522 |
| `subdiagnostic_hybrid_cbm_independent` | `subdiagnostic` | 0.8254 / 0.3011 | 0.8926 / 0.2494 | 0.9228 / 0.6373 | 0.8803 / 0.8118 |
| `subdiagnostic_hybrid_cbm_sequential` | `subdiagnostic` | 0.8255 / 0.2993 | 0.8884 / 0.2389 | 0.9297 / 0.6381 | 0.8812 / 0.8118 |
| `subdiagnostic_hybrid_cem` | `subdiagnostic` | 0.8407 / 0.3353 | 0.8977 / 0.3299 | 0.9437 / 0.6555 | 0.8940 / 0.7075 |
| `superdiagnostic_blackbox` | `superdiagnostic` | 0.8125 / 0.4812 | 0.8995 / 0.2844 | 0.9085 / 0.6455 | 0.8735 / — |
| `superdiagnostic_clinical_12lead_blackbox_500hz` | `superdiagnostic` | 0.8330 / 0.4944 | 0.9069 / 0.2969 | 0.8957 / 0.5219 | 0.8785 / — |
| `superdiagnostic_clinical_12lead_cbm_independent` | `superdiagnostic` | 0.8210 / 0.4875 | 0.8770 / 0.2751 | 0.8895 / 0.6623 | 0.8625 / 0.8059 |
| `superdiagnostic_clinical_12lead_cbm_independent_500hz` | `superdiagnostic` | 0.8114 / 0.4855 | 0.8727 / 0.2688 | 0.8988 / 0.6863 | 0.8610 / 0.8122 |
| `superdiagnostic_clinical_12lead_cbm_joint` | `superdiagnostic` | 0.8370 / 0.5013 | 0.9121 / 0.3105 | 0.9084 / 0.6030 | 0.8858 / 0.6673 |
| `superdiagnostic_clinical_12lead_cbm_joint_500hz` | `superdiagnostic` | 0.8410 / 0.5021 | 0.8994 / 0.3003 | 0.8967 / 0.6010 | 0.8790 / 0.6750 |
| `superdiagnostic_clinical_12lead_cbm_sequential` | `superdiagnostic` | 0.8247 / 0.4919 | 0.8841 / 0.2731 | 0.9009 / 0.6489 | 0.8699 / 0.8059 |
| `superdiagnostic_clinical_12lead_cbm_sequential_500hz` | `superdiagnostic` | 0.8068 / 0.4866 | 0.8752 / 0.2833 | 0.9021 / 0.6726 | 0.8614 / 0.8122 |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | 0.8238 / 0.4934 | 0.9089 / 0.2994 | 0.8947 / 0.5649 | 0.8758 / 0.6947 |
| `superdiagnostic_clinical_12lead_cem_500hz` | `superdiagnostic` | 0.8181 / 0.5034 | 0.9081 / 0.2950 | 0.9013 / 0.5810 | 0.8758 / 0.6690 |
| `superdiagnostic_clinical_12lead_multitask` | `superdiagnostic` | 0.8405 / 0.4962 | 0.9147 / 0.2963 | 0.8903 / 0.4540 | 0.8818 / 0.6975 |
| `superdiagnostic_clinical_12lead_multitask_500hz` | `superdiagnostic` | 0.8250 / 0.5089 | 0.9083 / 0.2930 | 0.9102 / 0.6489 | 0.8812 / 0.7116 |
| `superdiagnostic_hybrid_cbm_independent` | `superdiagnostic` | 0.8222 / 0.4769 | 0.8778 / 0.2841 | 0.8865 / 0.6125 | 0.8622 / 0.8076 |
| `superdiagnostic_hybrid_cbm_joint` | `superdiagnostic` | 0.8322 / 0.5064 | 0.9031 / 0.2984 | 0.9077 / 0.6071 | 0.8810 / 0.6467 |
| `superdiagnostic_hybrid_cbm_sequential` | `superdiagnostic` | 0.8321 / 0.4890 | 0.8864 / 0.2737 | 0.8943 / 0.6338 | 0.8709 / 0.8076 |
| `superdiagnostic_hybrid_cem` | `superdiagnostic` | 0.8174 / 0.4908 | 0.9048 / 0.2908 | 0.9072 / 0.4843 | 0.8765 / 0.6773 |
| `superdiagnostic_hybrid_multitask` | `superdiagnostic` | 0.8203 / 0.5057 | 0.9070 / 0.2890 | 0.9015 / 0.6079 | 0.8763 / 0.6744 |
| `superdiagnostic_minimal_cbm_independent` | `superdiagnostic` | 0.6285 / 0.3860 | 0.7078 / 0.1655 | 0.7369 / 0.5337 | 0.6911 / 0.8867 |
| `superdiagnostic_minimal_cbm_joint` | `superdiagnostic` | 0.8010 / 0.4849 | 0.8913 / 0.2991 | 0.8465 / 0.5335 | 0.8463 / 0.5305 |
| `superdiagnostic_minimal_cbm_sequential` | `superdiagnostic` | 0.6429 / 0.3937 | 0.7148 / 0.1734 | 0.7565 / 0.5486 | 0.7047 / 0.8867 |
| `superdiagnostic_minimal_cem` | `superdiagnostic` | 0.8418 / 0.5079 | 0.9196 / 0.3093 | 0.9066 / 0.5790 | 0.8893 / 0.7517 |
| `superdiagnostic_minimal_multitask` | `superdiagnostic` | 0.8328 / 0.4999 | 0.9136 / 0.2940 | 0.9142 / 0.5561 | 0.8869 / 0.7705 |
| `superdiagnostic_rich_cbm_independent` | `superdiagnostic` | 0.7954 / 0.4670 | 0.8677 / 0.2541 | 0.8710 / 0.6953 | 0.8447 / 0.8221 |
| `superdiagnostic_rich_cbm_joint` | `superdiagnostic` | 0.8280 / 0.5070 | 0.8993 / 0.3049 | 0.8935 / 0.5843 | 0.8736 / 0.6629 |
| `superdiagnostic_rich_cbm_sequential` | `superdiagnostic` | 0.8031 / 0.4770 | 0.8740 / 0.2645 | 0.8829 / 0.7072 | 0.8533 / 0.8221 |
| `superdiagnostic_rich_cem` | `superdiagnostic` | 0.8240 / 0.5037 | 0.9199 / 0.2975 | 0.9215 / 0.5807 | 0.8885 / 0.7047 |
| `superdiagnostic_rich_multitask` | `superdiagnostic` | 0.8432 / 0.5065 | 0.9144 / 0.2973 | 0.9059 / 0.5734 | 0.8878 / 0.7217 |

## 3. CEM Embedding Residual Probe (Controlled for Ground-Truth Concepts)

| Run | Task | Concept Set | Linear AUROC (c_gt → +emb) | Linear Gain | MLP AUROC (c_gt → +emb) | MLP Gain |
|---|---|---|---:|---:|---:|---:|
| `rhythm_clinical_12lead_cem` | `rhythm` | `clinical_12lead` | 0.7585 → 0.8503 | 0.0918 | 0.5636 → 0.8866 | 0.3230 |
| `rhythm_clinical_12lead_cem_500hz` | `rhythm` | `clinical_12lead` | 0.7585 → 0.8441 | 0.0856 | 0.5636 → 0.8428 | 0.2792 |
| `rhythm_hybrid_cem` | `rhythm` | `hybrid` | 0.7566 → 0.8518 | 0.0952 | 0.6285 → 0.8727 | 0.2442 |
| `subdiagnostic_clinical_12lead_cem` | `subdiagnostic` | `clinical_12lead` | 0.8237 → 0.8653 | 0.0416 | 0.6480 → 0.8833 | 0.2353 |
| `subdiagnostic_clinical_12lead_cem_500hz` | `subdiagnostic` | `clinical_12lead` | 0.8237 → 0.8653 | 0.0416 | 0.6480 → 0.8543 | 0.2063 |
| `subdiagnostic_hybrid_cem` | `subdiagnostic` | `hybrid` | 0.8259 → 0.8580 | 0.0321 | 0.6840 → 0.8769 | 0.1929 |
| `superdiagnostic_clinical_12lead_cem` | `superdiagnostic` | `clinical_12lead` | 0.8729 → 0.9202 | 0.0473 | 0.8558 → 0.9282 | 0.0724 |
| `superdiagnostic_clinical_12lead_cem_500hz` | `superdiagnostic` | `clinical_12lead` | 0.8729 → 0.9215 | 0.0486 | 0.8558 → 0.9292 | 0.0734 |
| `superdiagnostic_hybrid_cem` | `superdiagnostic` | `hybrid` | 0.8880 → 0.9243 | 0.0363 | 0.8764 → 0.9295 | 0.0531 |
| `superdiagnostic_minimal_cem` | `superdiagnostic` | `minimal` | 0.6842 → 0.9313 | 0.2471 | 0.6521 → 0.9289 | 0.2768 |
| `superdiagnostic_rich_cem` | `superdiagnostic` | `rich` | 0.8577 → 0.9269 | 0.0692 | 0.8284 → 0.9289 | 0.1005 |

## 4. Paired 100 Hz vs. Native 500 Hz Comparison (`clinical_12lead`)

| Model | Task | 100 Hz Fold-10 AUROC / r_c | 500 Hz Fold-10 AUROC / r_c | 100 Hz OOD AUROC / r_c | 500 Hz OOD AUROC / r_c | Δ Fold-10 AUROC |
|---|---|---|---|---|---|---:|
| `cbm_sequential` | `rhythm` | 0.9109 / 0.8527 | 0.9133 / 0.8673 | 0.9085 / 0.8069 | 0.9129 / 0.8241 | +0.0024 |
| `cem` | `rhythm` | 0.9460 / 0.7114 | 0.9353 / 0.7730 | 0.9398 / 0.6566 | 0.9508 / 0.7174 | -0.0107 |
| `cbm_sequential` | `subdiagnostic` | 0.9088 / 0.8570 | 0.9098 / 0.8680 | 0.8792 / 0.8135 | 0.8908 / 0.8225 | +0.0010 |
| `cem` | `subdiagnostic` | 0.9299 / 0.7743 | 0.9249 / 0.7989 | 0.8942 / 0.7335 | 0.8826 / 0.7522 | -0.0050 |
| `blackbox` | `superdiagnostic` | 0.9319 / — | 0.9379 / — | 0.8735 / — | 0.8785 / — | +0.0060 |
| `cbm_independent` | `superdiagnostic` | 0.8903 / 0.8536 | 0.8897 / 0.8579 | 0.8625 / 0.8059 | 0.8610 / 0.8122 | -0.0006 |
| `cbm_joint` | `superdiagnostic` | 0.9263 / 0.7109 | 0.9332 / 0.7323 | 0.8858 / 0.6673 | 0.8790 / 0.6750 | +0.0069 |
| `cbm_sequential` | `superdiagnostic` | 0.8945 / 0.8536 | 0.8943 / 0.8579 | 0.8699 / 0.8059 | 0.8614 / 0.8122 | -0.0002 |
| `cem` | `superdiagnostic` | 0.9283 / 0.7430 | 0.9336 / 0.7214 | 0.8758 / 0.6947 | 0.8758 / 0.6690 | +0.0053 |
| `multitask` | `superdiagnostic` | 0.9311 / 0.7476 | 0.9343 / 0.7639 | 0.8818 / 0.6975 | 0.8812 / 0.7116 | +0.0032 |
