# Gate 2 Stage 2 Pure-CPU Formal OOF Report (Train 287)

- Protocol: `gate2-stage2-formal-cpu-oof-v1`
- Stop point: `gate2_stage2_oof_complete_awaiting_review`
- Git revision: `4c7ce4a9a4a6b7c04f68468dc23c9de5a5aa483f` (`code_dirty=False`)
- Spec v1 SHA256: `d7eb708b59a34a34fe98a8faef61d96d9d1e42892f3a2cbd467c633d8e77d427`
- Stage 1 SHA256: `de2554fdbfb0e1f3408a5582396174f6100d9905dae1ac46674f4cc0f80d649e`
- Bootstrap: chain-clustered paired percentile, `B=10000`, `seed=0` (all intervals conditional on fitted OOF models)
- Strict boundaries: `gate_dev_locked_test_opened=0`, `gpu_touched=False`, `cuda_initialized=False`, `forbidden_modules=[]`

## 1. Confirmatory Tests (Union-871 Primary, LR; Q1 IUT + Q2 Key Secondary, Joint One-Sided FWER <= 0.05)

| Population | Q1 `Delta_det` (No-Peek − Detector `tau=0.88`) | Q1 `Delta_fixed` (No-Peek − InFold-Fixed) | Q1 IUT (`LCL>0` both) | Q2 `Delta_info` (Shared Informed − Blind) | Q2 (`LCL>0`) | Q2 Flip Rate / Discordant |
|---|---|---|---|---|---|---|
| **union** (primary) | +0.0723 [+0.0425, +0.1037] (p=0.0000) | +0.0643 [+0.0397, +0.0893] (p=0.0000) | **True** | -0.0034 [-0.0135, +0.0058] (p=0.7923) | **False** | 0.1206 / 19 |
| natural | +0.0745 [+0.0210, +0.1304] (p=0.0026) | +0.0532 [+0.0038, +0.1026] (p=0.0180) | **True** | -0.0177 [-0.0366, +0.0000] (p=0.9871) | **False** | 0.1383 / 7 |
| directed_nonoverlap | +0.0713 [+0.0353, +0.1088] (p=0.0000) | +0.0696 [+0.0412, +0.0993] (p=0.0000) | **True** | +0.0034 [-0.0078, +0.0151] (p=0.3302) | **False** | 0.1121 / 12 |

## 2. Main Support `Union-871` Strategy Summary (LR & Baselines, Candidate-Weighted Primary + Chain-Equal Sensitivity)

| Strategy | Local Joint OK (Cand-Wt) | Local Joint OK (Chain-Eq) | Cur OK at Handoff | Next Uncond | Next \| Ran Next (Desc) | Mean Cost Steps | Actions |
|---|---|---|---|---|---|---:|---|
| `no_peek_lr` | 0.6946 [0.6536, 0.7353] | 0.7090 [0.6677, 0.7494] | 0.8060 [0.7736, 0.8371] | 0.7725 [0.7363, 0.8082] | 0.8296 [0.7991, 0.8600] | 111.0 | `{'direct_continue': 293, 'direct_handoff': 466, 'direct_repair': 112}` |
| `detector_tau_0_88` | 0.6223 [0.5732, 0.6705] | 0.6067 [0.5564, 0.6571] | 0.7325 [0.6946, 0.7692] | 0.6742 [0.6255, 0.7216] | 0.8108 [0.7734, 0.8469] | 131.4 | `{'direct_continue': 487, 'direct_handoff': 384}` |
| `in_fold_fixed_direct` | 0.6303 [0.5903, 0.6708] | 0.6291 [0.5876, 0.6711] | 0.7268 [0.6940, 0.7592] | 0.7978 [0.7635, 0.8310] | 0.7978 [0.7635, 0.8310] | 97.9 | `{'direct_handoff': 871}` |
| `shared_informed_lr` | 0.6980 [0.6582, 0.7373] | 0.7078 [0.6682, 0.7470] | 0.8175 [0.7866, 0.8470] | 0.7837 [0.7503, 0.8176] | 0.8218 [0.7911, 0.8521] | 120.7 | `{'peek_continue': 225, 'peek_handoff': 494, 'peek_repair': 152}` |
| `shared_blind_lr` | 0.7015 [0.6620, 0.7408] | 0.7118 [0.6722, 0.7516] | 0.8197 [0.7888, 0.8495] | 0.7851 [0.7514, 0.8190] | 0.8196 [0.7889, 0.8505] | 120.3 | `{'peek_continue': 206, 'peek_handoff': 512, 'peek_repair': 153}` |
| `independent_blind_lr` | 0.6992 [0.6594, 0.7391] | 0.7104 [0.6707, 0.7500] | 0.8197 [0.7892, 0.8493] | 0.7837 [0.7493, 0.8177] | 0.8182 [0.7871, 0.8490] | 120.2 | `{'peek_continue': 204, 'peek_handoff': 515, 'peek_repair': 152}` |
| `in_fold_fixed_peek` | 0.6785 [0.6402, 0.7161] | 0.6791 [0.6385, 0.7196] | 0.7773 [0.7461, 0.8076] | 0.8132 [0.7808, 0.8449] | 0.8132 [0.7808, 0.8449] | 106.8 | `{'peek_handoff': 871}` |
| `fixed_direct_continue` | 0.5982 [0.5552, 0.6414] | 0.5898 [0.5435, 0.6353] | 0.7061 [0.6701, 0.7415] | 0.6447 [0.5989, 0.6890] | 0.8095 [0.7722, 0.8456] | 149.2 | `{'direct_continue': 871}` |
| `fixed_direct_handoff` | 0.6303 [0.5903, 0.6708] | 0.6291 [0.5876, 0.6711] | 0.7268 [0.6940, 0.7592] | 0.7978 [0.7635, 0.8310] | 0.7978 [0.7635, 0.8310] | 97.9 | `{'direct_handoff': 871}` |
| `fixed_direct_repair` | 0.5522 [0.5115, 0.5942] | 0.5571 [0.5127, 0.6007] | 0.6693 [0.6359, 0.7027] | 0.6081 [0.5646, 0.6513] | 0.7945 [0.7595, 0.8283] | 163.3 | `{'direct_repair': 871}` |
| `fixed_peek_continue` | 0.5809 [0.5400, 0.6226] | 0.5867 [0.5426, 0.6305] | 0.6866 [0.6519, 0.7216] | 0.6362 [0.5930, 0.6791] | 0.8207 [0.7849, 0.8547] | 160.3 | `{'peek_continue': 871}` |
| `fixed_peek_handoff` | 0.6785 [0.6402, 0.7161] | 0.6791 [0.6385, 0.7196] | 0.7773 [0.7461, 0.8076] | 0.8132 [0.7808, 0.8449] | 0.8132 [0.7808, 0.8449] | 106.8 | `{'peek_handoff': 871}` |
| `fixed_peek_repair` | 0.5672 [0.5270, 0.6085] | 0.5711 [0.5280, 0.6149] | 0.6889 [0.6561, 0.7217] | 0.6222 [0.5793, 0.6648] | 0.7968 [0.7612, 0.8321] | 168.4 | `{'peek_repair': 871}` |

## 3. Stratified `Natural-282` and `Directed-Nonoverlap-589` Key Strategies (LR & Baselines)

### Natural-282

| Strategy | Local Joint OK (Cand-Wt) | Local Joint OK (Chain-Eq) | Mean Cost Steps | Actions |
|---|---|---|---:|---|
| `no_peek_lr` | 0.7340 [0.6629, 0.7981] | 0.7299 [0.6586, 0.7957] | 108.6 | `{'direct_continue': 107, 'direct_handoff': 138, 'direct_repair': 37}` |
| `detector_tau_0_88` | 0.6596 [0.5755, 0.7368] | 0.6282 [0.5406, 0.7111] | 125.9 | `{'direct_continue': 160, 'direct_handoff': 122}` |
| `in_fold_fixed_direct` | 0.6809 [0.6162, 0.7423] | 0.6576 [0.5871, 0.7252] | 95.4 | `{'direct_handoff': 282}` |
| `shared_informed_lr` | 0.7234 [0.6558, 0.7897] | 0.7259 [0.6582, 0.7898] | 122.1 | `{'peek_continue': 81, 'peek_handoff': 145, 'peek_repair': 56}` |
| `shared_blind_lr` | 0.7411 [0.6746, 0.8047] | 0.7424 [0.6750, 0.8060] | 119.8 | `{'peek_continue': 67, 'peek_handoff': 157, 'peek_repair': 58}` |
| `independent_blind_lr` | 0.7340 [0.6678, 0.7987] | 0.7368 [0.6688, 0.8010] | 118.7 | `{'peek_continue': 68, 'peek_handoff': 154, 'peek_repair': 60}` |
| `in_fold_fixed_peek` | 0.7128 [0.6509, 0.7705] | 0.7062 [0.6398, 0.7702] | 104.6 | `{'peek_handoff': 282}` |

### Directed-Nonoverlap-589

| Strategy | Local Joint OK (Cand-Wt) | Local Joint OK (Chain-Eq) | Mean Cost Steps | Actions |
|---|---|---|---:|---|
| `no_peek_lr` | 0.6757 [0.6239, 0.7257] | 0.6981 [0.6466, 0.7479] | 112.1 | `{'direct_continue': 186, 'direct_handoff': 328, 'direct_repair': 75}` |
| `detector_tau_0_88` | 0.6044 [0.5440, 0.6618] | 0.5956 [0.5342, 0.6555] | 134.1 | `{'direct_continue': 327, 'direct_handoff': 262}` |
| `in_fold_fixed_direct` | 0.6061 [0.5541, 0.6564] | 0.6143 [0.5617, 0.6654] | 99.1 | `{'direct_handoff': 589}` |
| `shared_informed_lr` | 0.6859 [0.6367, 0.7341] | 0.6984 [0.6492, 0.7461] | 120.0 | `{'peek_continue': 144, 'peek_handoff': 349, 'peek_repair': 96}` |
| `shared_blind_lr` | 0.6825 [0.6325, 0.7299] | 0.6960 [0.6459, 0.7440] | 120.5 | `{'peek_continue': 139, 'peek_handoff': 355, 'peek_repair': 95}` |
| `independent_blind_lr` | 0.6825 [0.6328, 0.7303] | 0.6967 [0.6471, 0.7450] | 120.9 | `{'peek_continue': 136, 'peek_handoff': 361, 'peek_repair': 92}` |
| `in_fold_fixed_peek` | 0.6621 [0.6120, 0.7101] | 0.6650 [0.6120, 0.7149] | 107.9 | `{'peek_handoff': 589}` |

## 4. Descriptive Total-Intervention Contrast (Non-Confirmatory Q3: `Shared Informed LR − No-Peek LR`)

| Population | `Local Joint OK` Diff (Cand-Wt) | `Cost Steps` Diff (Cand-Wt) | Note |
|---|---|---|---|
| `union` | +0.0034 [-0.0244, +0.0317] | +9.7497 [+3.9567, +15.5530] | Total intervention diff (not pure visual VoI) |
| `natural` | -0.0106 [-0.0604, +0.0395] | +13.4610 [+1.6275, +25.6091] | Total intervention diff (not pure visual VoI) |
| `directed_nonoverlap` | +0.0102 [-0.0233, +0.0435] | +7.9728 [+1.3774, +14.4492] | Total intervention diff (not pure visual VoI) |

## 5. Pre-Declared Sensitivity Supports (`874` No-Peek & `872` Valid Peek, LR)

- No-Peek sensitivity `874` (`t=350`: 1 row, `t=360`: 2 rows): `No-Peek LR` = 0.6945 [0.6535, 0.7354], `Delta_det` = +0.0732 [+0.0436, +0.1043], `Delta_fixed` = +0.0652 [+0.0406, +0.0901].
- Peek sensitivity `872` (`peek_infeasible_excluded_n = 2`): `Shared Informed LR` = 0.6972 [0.6575, 0.7366], `Shared Blind LR` = 0.7007 [0.6613, 0.7402], `Delta_info` = -0.0034 [-0.0134, +0.0058].

## 6. Non-Confirmatory Appendix: HGB (24-Grid F.2 & Fixed-Seed `{0,1,2}` Sensitivity) on `Union-871`

| Strategy | Local Joint OK (Union Cand-Wt) | Local Joint OK (Natural Cand-Wt) | Paired Diff vs Key Baseline (Union) |
|---|---|---|---|
| `no_peek_hgb_f2` | 0.6923 [0.6514, 0.7333] | 0.7589 [0.6873, 0.8249] | +0.0620 [+0.0389, +0.0849] |
| `no_peek_hgb_seed0` | 0.6923 [0.6514, 0.7333] | 0.7589 [0.6873, 0.8249] | +0.0620 [+0.0389, +0.0849] |
| `no_peek_hgb_seed1` | 0.6923 [0.6514, 0.7333] | 0.7589 [0.6873, 0.8249] | +0.0620 [+0.0389, +0.0849] |
| `no_peek_hgb_seed2` | 0.6923 [0.6514, 0.7333] | 0.7589 [0.6873, 0.8249] | +0.0620 [+0.0389, +0.0849] |
| `shared_informed_hgb_f2` | 0.6889 [0.6494, 0.7278] | 0.7199 [0.6502, 0.7864] | +0.0000 [+0.0000, +0.0000] |
| `shared_blind_hgb_f2` | 0.6889 [0.6494, 0.7278] | 0.7199 [0.6502, 0.7864] | — |
| `shared_informed_hgb_seed0` | 0.6889 [0.6494, 0.7278] | 0.7199 [0.6502, 0.7864] | +0.0000 [+0.0000, +0.0000] |
| `shared_informed_hgb_seed1` | 0.6889 [0.6494, 0.7278] | 0.7199 [0.6502, 0.7864] | +0.0000 [+0.0000, +0.0000] |
| `shared_informed_hgb_seed2` | 0.6889 [0.6494, 0.7278] | 0.7199 [0.6502, 0.7864] | +0.0000 [+0.0000, +0.0000] |
| `independent_blind_hgb_f2` | 0.6900 [0.6506, 0.7293] | 0.7234 [0.6551, 0.7899] | — |
