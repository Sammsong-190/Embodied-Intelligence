# Gate 1B M1 CPU analysis report

Stop point: `m1_cpu_analysis_complete_awaiting_review`. Analysis source digest `f75ff1a2c04dc08d83d07ef7b1fd83c12aa096d140c8bd0c2909ee2f53e041f8`. All results are development-side exploratory, single-point local counterfactual cache results. They are not whole-chain or autonomous-policy success rates. No selector was trained, no cross-fitted policy was estimated, no simulator or CUDA was used, and `gate2_started=false`.

## 1. Populations

| Population | Chains | With candidates | Zero | Candidates | Valid Peek |
|---|---:|---:|---:|---:|---:|
| natural | 100 | 96 | 4 | 283 | 283 |
| directed_nonoverlap | 187 | 185 | 2 | 591 | 589 |
| overlap | 26 | 24 | 2 | 78 | 78 |
| directed_full | 213 | 209 | 4 | 669 | 667 |
| union | 287 | 281 | 6 | 874 | 872 |

Denominators: `direct_handoff_recorded`=874, `direct_continue_repair_current_budget`=872, `valid_peek`=872, `peek_continue_repair_post_peek_budget`=871, `peek_reference_valid`=2616, `peek_and_stay_chains`=60.

## 2. Lineage

Lineage counts: {'natural_kept_early_769036b': 2, 'natural_kept_4444969': 244, 'natural_repair_3f895a4': 37, 'directed_c8c2e1e': 591}. Core files differing: {'769036b_vs_4444969': ['scripts/gate1b_4chain_gpu_batch.py'], '4444969_vs_3f895a4': ['scripts/gate1b_4chain_gpu_batch.py'], '3f895a4_vs_c8c2e1e': [], '8995dfd_vs_769036b': []}. The affected set equals the repair manifest: True (n=37). Retained next-task name and language comparability: 192 checked, 0 mismatches. Directed session next-task name and language checks passed: 2483.

core files are NOT byte-identical across the three data batches: gate1b_4chain_gpu_batch.py differs between 769036b/4444969 and 3f895a4; the other five core files are identical across all listed commits. first launch at HEAD 769036b completed 2 atoms before exit 143; the resumed 4444969 run reported skipped_existing=2. Both are non-truncated, so their next-task decision equals the repaired logic; name/lang comparability is checked below.

## 3. Budget boundaries

- Directed index 180 (`48b1738a5c56…`, t=360): sealed `oracle_last`=True, shared `oracle_before_peek`=None, `direct_handoff` OK=True, `peek_handoff` without Peek ran the next task=True; statuses {'direct_continue': 'not_executable_no_current_budget', 'direct_handoff': 'executed', 'direct_repair': 'not_executable_no_current_budget', 'peek_continue': 'not_executable_peek_insufficient_budget', 'peek_handoff': 'handoff_without_peek_insufficient_budget', 'peek_repair': 'not_executable_peek_insufficient_budget'}.
- Directed index 243 (`5a997fa8ca72…`, t=360): sealed `oracle_last`=True, shared `oracle_before_peek`=None, `direct_handoff` OK=True, `peek_handoff` without Peek ran the next task=True; statuses {'direct_continue': 'not_executable_no_current_budget', 'direct_handoff': 'executed', 'direct_repair': 'not_executable_no_current_budget', 'peek_continue': 'not_executable_peek_insufficient_budget', 'peek_handoff': 'handoff_without_peek_insufficient_budget', 'peek_repair': 'not_executable_peek_insufficient_budget'}.
- Natural `a34fb5fbf5a6…_s2_t350`: valid Peek=True; `peek_continue` {'cur_ok_at_handoff': False, 'cur_reached_phys_limit': True, 'current_continuation_steps': 0, 'cur_event': 'insufficient_observation'}; `peek_repair` blocked=True; statuses {'direct_continue': 'executed', 'direct_handoff': 'executed', 'direct_repair': 'executed', 'peek_continue': 'executed_budget_exhausted_after_peek', 'peek_handoff': 'executed', 'peek_repair': 'executed_budget_exhausted_after_peek'}.

### 4. Fixed arms: natural (main table; candidate-weighted rate [95% chain-cluster CI])

| Arm | Rows | Handed off | OK at handoff | Next OK given ran next | Entered next and OK (non-last) | Local joint OK | Mean steps | Chain-equal joint |
|---|---:|---|---|---|---|---|---:|---|
| direct_continue | 283 | 0.774 [0.714, 0.826] (219/283) | 0.728 [0.664, 0.784] (206/283) | 0.836 [0.768, 0.894] (153/183) | 0.668 [0.587, 0.740] (153/229) | 0.640 [0.564, 0.705] (181/283) | 138.4 | 0.633 [0.552, 0.702] |
| direct_handoff | 283 | 1.000 [1.000, 1.000] (283/283) | 0.756 [0.705, 0.803] (214/283) | 0.834 [0.776, 0.883] (191/229) | 0.834 [0.776, 0.883] (191/229) | 0.678 [0.614, 0.739] (192/283) | 95.4 | 0.657 [0.589, 0.722] |
| direct_repair | 283 | 0.739 [0.679, 0.797] (209/283) | 0.693 [0.633, 0.753] (196/283) | 0.861 [0.806, 0.911] (149/173) | 0.651 [0.578, 0.722] (149/229) | 0.615 [0.545, 0.685] (174/283) | 143.0 | 0.615 [0.541, 0.687] |
| peek_continue | 283 | 0.756 [0.702, 0.805] (214/283) | 0.717 [0.659, 0.772] (203/283) | 0.859 [0.802, 0.913] (152/177) | 0.664 [0.596, 0.734] (152/229) | 0.636 [0.567, 0.704] (180/283) | 147.2 | 0.636 [0.560, 0.708] |
| peek_handoff | 283 | 1.000 [1.000, 1.000] (283/283) | 0.788 [0.738, 0.836] (223/283) | 0.838 [0.782, 0.891] (192/229) | 0.838 [0.782, 0.891] (192/229) | 0.710 [0.648, 0.767] (201/283) | 104.6 | 0.705 [0.639, 0.770] |
| peek_repair | 283 | 0.756 [0.702, 0.809] (214/283) | 0.703 [0.648, 0.761] (199/283) | 0.852 [0.796, 0.906] (150/176) | 0.655 [0.585, 0.726] (150/229) | 0.618 [0.551, 0.690] (175/283) | 153.0 | 0.620 [0.548, 0.690] |

Common executable subset (282 rows), local joint OK: direct_continue=0.642, direct_handoff=0.681, direct_repair=0.617, peek_continue=0.638, peek_handoff=0.713, peek_repair=0.621.

### 4. Fixed arms: directed_nonoverlap (main table; candidate-weighted rate [95% chain-cluster CI])

| Arm | Rows | Handed off | OK at handoff | Next OK given ran next | Entered next and OK (non-last) | Local joint OK | Mean steps | Chain-equal joint |
|---|---:|---|---|---|---|---|---:|---|
| direct_continue | 589 | 0.739 [0.698, 0.776] (435/589) | 0.694 [0.651, 0.736] (409/589) | 0.797 [0.749, 0.839] (306/384) | 0.632 [0.578, 0.684] (306/484) | 0.577 [0.524, 0.627] (340/589) | 154.1 | 0.567 [0.511, 0.619] |
| direct_handoff | 591 | 1.000 [1.000, 1.000] (591/591) | 0.712 [0.671, 0.754] (421/591) | 0.780 [0.734, 0.821] (379/486) | 0.780 [0.734, 0.821] (379/486) | 0.606 [0.557, 0.655] (358/591) | 99.5 | 0.614 [0.567, 0.665] |
| direct_repair | 589 | 0.699 [0.662, 0.736] (412/589) | 0.657 [0.616, 0.695] (387/589) | 0.763 [0.721, 0.804] (284/372) | 0.587 [0.534, 0.638] (284/484) | 0.521 [0.472, 0.570] (307/589) | 172.8 | 0.527 [0.472, 0.578] |
| peek_continue | 589 | 0.713 [0.673, 0.751] (420/589) | 0.671 [0.627, 0.714] (395/589) | 0.803 [0.755, 0.843] (301/375) | 0.622 [0.565, 0.674] (301/484) | 0.553 [0.501, 0.602] (326/589) | 166.3 | 0.560 [0.502, 0.611] |
| peek_handoff | 589 | 1.000 [1.000, 1.000] (589/589) | 0.771 [0.731, 0.808] (454/589) | 0.802 [0.762, 0.840] (388/484) | 0.802 [0.762, 0.840] (388/484) | 0.662 [0.614, 0.710] (390/589) | 107.9 | 0.665 [0.615, 0.715] |
| peek_repair | 589 | 0.716 [0.680, 0.750] (422/589) | 0.681 [0.645, 0.717] (401/589) | 0.771 [0.725, 0.813] (293/380) | 0.605 [0.553, 0.653] (293/484) | 0.542 [0.495, 0.585] (319/589) | 175.5 | 0.545 [0.495, 0.595] |

Common executable subset (589 rows), local joint OK: direct_continue=0.577, direct_handoff=0.606, direct_repair=0.521, peek_continue=0.553, peek_handoff=0.662, peek_repair=0.542.

`peek_handoff` rows without a Peek, reported separately: [{'key': '48b1738a5c56179e5439761d3fcd898b47ef0d0b542e942597477f324361c1f7_s3_t360', 'arm_status': 'handoff_without_peek_insufficient_budget', 'cur_ok_at_handoff': True, 'cur_ok_source': 'gate1a_block_at_t_cand.oracle_last|no_peek_executed', 'ran_next_subtask': True, 'next_ok_at_handoff': False, 'local_joint_ok': False}, {'key': '5a997fa8ca72f962a8e40428dd1a21b58d53cf3a0b444662385886a5cc925204_s3_t360', 'arm_status': 'handoff_without_peek_insufficient_budget', 'cur_ok_at_handoff': True, 'cur_ok_source': 'gate1a_block_at_t_cand.oracle_last|no_peek_executed', 'ran_next_subtask': True, 'next_ok_at_handoff': True, 'local_joint_ok': True}].

### 4. Fixed arms: directed_full (main table; candidate-weighted rate [95% chain-cluster CI])

| Arm | Rows | Handed off | OK at handoff | Next OK given ran next | Entered next and OK (non-last) | Local joint OK | Mean steps | Chain-equal joint |
|---|---:|---|---|---|---|---|---:|---|
| direct_continue | 667 | 0.736 [0.698, 0.773] (491/667) | 0.697 [0.655, 0.736] (465/667) | 0.814 [0.770, 0.853] (350/430) | 0.638 [0.585, 0.688] (350/549) | 0.591 [0.541, 0.639] (394/667) | 150.1 | 0.575 [0.523, 0.627] |
| direct_handoff | 669 | 1.000 [1.000, 1.000] (669/669) | 0.726 [0.687, 0.765] (486/669) | 0.786 [0.745, 0.824] (433/551) | 0.786 [0.745, 0.824] (433/551) | 0.626 [0.577, 0.673] (419/669) | 97.9 | 0.630 [0.580, 0.677] |
| direct_repair | 667 | 0.703 [0.668, 0.740] (469/667) | 0.663 [0.624, 0.701] (442/667) | 0.773 [0.730, 0.812] (323/418) | 0.588 [0.536, 0.635] (323/549) | 0.532 [0.487, 0.578] (355/667) | 168.8 | 0.531 [0.480, 0.581] |
| peek_continue | 667 | 0.718 [0.679, 0.756] (479/667) | 0.679 [0.638, 0.719] (453/667) | 0.818 [0.775, 0.856] (347/424) | 0.632 [0.581, 0.681] (347/549) | 0.571 [0.524, 0.618] (381/667) | 161.7 | 0.572 [0.521, 0.621] |
| peek_handoff | 667 | 1.000 [1.000, 1.000] (667/667) | 0.780 [0.741, 0.816] (520/667) | 0.805 [0.766, 0.843] (442/549) | 0.805 [0.766, 0.843] (442/549) | 0.676 [0.629, 0.722] (451/667) | 106.5 | 0.675 [0.627, 0.724] |
| peek_repair | 667 | 0.720 [0.686, 0.754] (480/667) | 0.685 [0.647, 0.723] (457/667) | 0.780 [0.737, 0.821] (333/427) | 0.607 [0.555, 0.656] (333/549) | 0.552 [0.506, 0.597] (368/667) | 172.1 | 0.549 [0.499, 0.597] |

Common executable subset (667 rows), local joint OK: direct_continue=0.591, direct_handoff=0.627, direct_repair=0.532, peek_continue=0.571, peek_handoff=0.676, peek_repair=0.552.

`peek_handoff` rows without a Peek, reported separately: [{'key': '48b1738a5c56179e5439761d3fcd898b47ef0d0b542e942597477f324361c1f7_s3_t360', 'arm_status': 'handoff_without_peek_insufficient_budget', 'cur_ok_at_handoff': True, 'cur_ok_source': 'gate1a_block_at_t_cand.oracle_last|no_peek_executed', 'ran_next_subtask': True, 'next_ok_at_handoff': False, 'local_joint_ok': False}, {'key': '5a997fa8ca72f962a8e40428dd1a21b58d53cf3a0b444662385886a5cc925204_s3_t360', 'arm_status': 'handoff_without_peek_insufficient_budget', 'cur_ok_at_handoff': True, 'cur_ok_source': 'gate1a_block_at_t_cand.oracle_last|no_peek_executed', 'ran_next_subtask': True, 'next_ok_at_handoff': True, 'local_joint_ok': True}].

### 4. Fixed arms: union (main table; candidate-weighted rate [95% chain-cluster CI])

| Arm | Rows | Handed off | OK at handoff | Next OK given ran next | Entered next and OK (non-last) | Local joint OK | Mean steps | Chain-equal joint |
|---|---:|---|---|---|---|---|---:|---|
| direct_continue | 872 | 0.750 [0.716, 0.783] (654/872) | 0.705 [0.669, 0.740] (615/872) | 0.810 [0.773, 0.846] (459/567) | 0.644 [0.598, 0.689] (459/713) | 0.597 [0.555, 0.642] (521/872) | 149.0 | 0.590 [0.545, 0.636] |
| direct_handoff | 874 | 1.000 [1.000, 1.000] (874/874) | 0.727 [0.693, 0.759] (635/874) | 0.797 [0.763, 0.831] (570/715) | 0.797 [0.763, 0.831] (570/715) | 0.629 [0.591, 0.670] (550/874) | 98.2 | 0.629 [0.589, 0.671] |
| direct_repair | 872 | 0.712 [0.680, 0.744] (621/872) | 0.669 [0.635, 0.701] (583/872) | 0.794 [0.761, 0.828] (433/545) | 0.607 [0.565, 0.650] (433/713) | 0.552 [0.512, 0.592] (481/872) | 163.1 | 0.557 [0.513, 0.599] |
| peek_continue | 872 | 0.727 [0.694, 0.760] (634/872) | 0.686 [0.652, 0.721] (598/872) | 0.821 [0.785, 0.854] (453/552) | 0.635 [0.591, 0.677] (453/713) | 0.580 [0.540, 0.622] (506/872) | 160.1 | 0.586 [0.543, 0.630] |
| peek_handoff | 872 | 1.000 [1.000, 1.000] (872/872) | 0.776 [0.746, 0.806] (677/872) | 0.813 [0.782, 0.845] (580/713) | 0.813 [0.782, 0.845] (580/713) | 0.678 [0.641, 0.716] (591/872) | 106.8 | 0.679 [0.641, 0.721] |
| peek_repair | 872 | 0.729 [0.699, 0.759] (636/872) | 0.688 [0.656, 0.721] (600/872) | 0.797 [0.762, 0.832] (443/556) | 0.621 [0.578, 0.664] (443/713) | 0.567 [0.527, 0.608] (494/872) | 168.2 | 0.571 [0.529, 0.614] |

Common executable subset (871 rows), local joint OK: direct_continue=0.598, direct_handoff=0.630, direct_repair=0.552, peek_continue=0.581, peek_handoff=0.679, peek_repair=0.567.

`peek_handoff` rows without a Peek, reported separately: [{'key': '48b1738a5c56179e5439761d3fcd898b47ef0d0b542e942597477f324361c1f7_s3_t360', 'arm_status': 'handoff_without_peek_insufficient_budget', 'cur_ok_at_handoff': True, 'cur_ok_source': 'gate1a_block_at_t_cand.oracle_last|no_peek_executed', 'ran_next_subtask': True, 'next_ok_at_handoff': False, 'local_joint_ok': False}, {'key': '5a997fa8ca72f962a8e40428dd1a21b58d53cf3a0b444662385886a5cc925204_s3_t360', 'arm_status': 'handoff_without_peek_insufficient_budget', 'cur_ok_at_handoff': True, 'cur_ok_source': 'gate1a_block_at_t_cand.oracle_last|no_peek_executed', 'ran_next_subtask': True, 'next_ok_at_handoff': True, 'local_joint_ok': True}].

## 5. Paired contrasts (Peek minus Direct)

| Population | Kind | Support | Outcome | Pairs | Chains | Difference [CI] | P1/D0 | P0/D1 | Mean extra steps |
|---|---|---|---|---:|---:|---|---:|---:|---:|
| natural | continue | S1 | cur_ok_at_handoff | 283 | 96 | -0.011 [-0.048, 0.028] | 12 | 15 | 8.8 |
| natural | continue | S1 | local_joint_ok | 283 | 96 | -0.004 [-0.049, 0.043] | 19 | 20 | 8.8 |
| natural | continue | S2 | cur_ok_at_handoff | 282 | 96 | -0.011 [-0.048, 0.028] | 12 | 15 | 8.9 |
| natural | continue | S2 | local_joint_ok | 282 | 96 | -0.004 [-0.049, 0.044] | 19 | 20 | 8.9 |
| natural | handoff | S1 | cur_ok_at_handoff | 283 | 96 | 0.032 [0.007, 0.059] | 12 | 3 | 9.2 |
| natural | handoff | S1 | local_joint_ok | 283 | 96 | 0.032 [-0.003, 0.069] | 18 | 9 | 9.2 |
| natural | handoff | S2 | cur_ok_at_handoff | 282 | 96 | 0.032 [0.007, 0.059] | 12 | 3 | 9.1 |
| natural | handoff | S2 | local_joint_ok | 282 | 96 | 0.032 [-0.004, 0.069] | 18 | 9 | 9.1 |
| natural | repair | S1 | cur_ok_at_handoff | 283 | 96 | 0.011 [-0.015, 0.040] | 8 | 5 | 10.1 |
| natural | repair | S1 | local_joint_ok | 283 | 96 | 0.004 [-0.030, 0.040] | 11 | 10 | 10.1 |
| natural | repair | S2 | cur_ok_at_handoff | 282 | 96 | 0.011 [-0.015, 0.040] | 8 | 5 | 10.1 |
| natural | repair | S2 | local_joint_ok | 282 | 96 | 0.004 [-0.030, 0.040] | 11 | 10 | 10.1 |
| directed_nonoverlap | continue | S1 | cur_ok_at_handoff | 589 | 185 | -0.024 [-0.051, 0.004] | 23 | 37 | 12.2 |
| directed_nonoverlap | continue | S1 | local_joint_ok | 589 | 185 | -0.024 [-0.056, 0.010] | 38 | 52 | 12.2 |
| directed_nonoverlap | continue | S2 | cur_ok_at_handoff | 589 | 185 | -0.024 [-0.051, 0.004] | 23 | 37 | 12.2 |
| directed_nonoverlap | continue | S2 | local_joint_ok | 589 | 185 | -0.024 [-0.056, 0.010] | 38 | 52 | 12.2 |
| directed_nonoverlap | handoff | S1 | cur_ok_at_handoff | 589 | 185 | 0.059 [0.040, 0.081] | 39 | 4 | 8.8 |
| directed_nonoverlap | handoff | S1 | local_joint_ok | 589 | 185 | 0.056 [0.030, 0.084] | 48 | 15 | 8.8 |
| directed_nonoverlap | handoff | S2 | cur_ok_at_handoff | 589 | 185 | 0.059 [0.040, 0.081] | 39 | 4 | 8.8 |
| directed_nonoverlap | handoff | S2 | local_joint_ok | 589 | 185 | 0.056 [0.030, 0.084] | 48 | 15 | 8.8 |
| directed_nonoverlap | repair | S1 | cur_ok_at_handoff | 589 | 185 | 0.024 [0.007, 0.042] | 23 | 9 | 2.7 |
| directed_nonoverlap | repair | S1 | local_joint_ok | 589 | 185 | 0.020 [-0.004, 0.045] | 34 | 22 | 2.7 |
| directed_nonoverlap | repair | S2 | cur_ok_at_handoff | 589 | 185 | 0.024 [0.007, 0.042] | 23 | 9 | 2.7 |
| directed_nonoverlap | repair | S2 | local_joint_ok | 589 | 185 | 0.020 [-0.004, 0.045] | 34 | 22 | 2.7 |
| directed_full | continue | S1 | cur_ok_at_handoff | 667 | 209 | -0.018 [-0.042, 0.008] | 27 | 39 | 11.6 |
| directed_full | continue | S1 | local_joint_ok | 667 | 209 | -0.019 [-0.051, 0.014] | 43 | 56 | 11.6 |
| directed_full | continue | S2 | cur_ok_at_handoff | 667 | 209 | -0.018 [-0.042, 0.008] | 27 | 39 | 11.6 |
| directed_full | continue | S2 | local_joint_ok | 667 | 209 | -0.019 [-0.051, 0.014] | 43 | 56 | 11.6 |
| directed_full | handoff | S1 | cur_ok_at_handoff | 667 | 209 | 0.054 [0.034, 0.073] | 41 | 5 | 8.9 |
| directed_full | handoff | S1 | local_joint_ok | 667 | 209 | 0.049 [0.025, 0.076] | 51 | 18 | 8.9 |
| directed_full | handoff | S2 | cur_ok_at_handoff | 667 | 209 | 0.054 [0.034, 0.073] | 41 | 5 | 8.9 |
| directed_full | handoff | S2 | local_joint_ok | 667 | 209 | 0.049 [0.025, 0.076] | 51 | 18 | 8.9 |
| directed_full | repair | S1 | cur_ok_at_handoff | 667 | 209 | 0.022 [0.006, 0.038] | 25 | 10 | 3.2 |
| directed_full | repair | S1 | local_joint_ok | 667 | 209 | 0.019 [-0.003, 0.043] | 37 | 24 | 3.2 |
| directed_full | repair | S2 | cur_ok_at_handoff | 667 | 209 | 0.022 [0.006, 0.038] | 25 | 10 | 3.2 |
| directed_full | repair | S2 | local_joint_ok | 667 | 209 | 0.019 [-0.003, 0.043] | 37 | 24 | 3.2 |
| union | continue | S1 | cur_ok_at_handoff | 872 | 281 | -0.019 [-0.041, 0.004] | 35 | 52 | 11.1 |
| union | continue | S1 | local_joint_ok | 872 | 281 | -0.017 [-0.045, 0.009] | 57 | 72 | 11.1 |
| union | continue | S2 | cur_ok_at_handoff | 871 | 281 | -0.020 [-0.041, 0.004] | 35 | 52 | 11.1 |
| union | continue | S2 | local_joint_ok | 871 | 281 | -0.017 [-0.045, 0.009] | 57 | 72 | 11.1 |
| union | handoff | S1 | cur_ok_at_handoff | 872 | 281 | 0.050 [0.034, 0.067] | 51 | 7 | 8.9 |
| union | handoff | S1 | local_joint_ok | 872 | 281 | 0.048 [0.026, 0.071] | 66 | 24 | 8.9 |
| union | handoff | S2 | cur_ok_at_handoff | 871 | 281 | 0.051 [0.034, 0.067] | 51 | 7 | 8.9 |
| union | handoff | S2 | local_joint_ok | 871 | 281 | 0.048 [0.026, 0.071] | 66 | 24 | 8.9 |
| union | repair | S1 | cur_ok_at_handoff | 872 | 281 | 0.019 [0.005, 0.034] | 31 | 14 | 5.1 |
| union | repair | S1 | local_joint_ok | 872 | 281 | 0.015 [-0.006, 0.035] | 45 | 32 | 5.1 |
| union | repair | S2 | cur_ok_at_handoff | 871 | 281 | 0.020 [0.005, 0.034] | 31 | 14 | 5.1 |
| union | repair | S2 | local_joint_ok | 871 | 281 | 0.015 [-0.006, 0.035] | 45 | 32 | 5.1 |

These are total intervention differences of the current implementation: lift, return, time advance, budget use, re-observation and action-cache reset. No information-restricted selector exists, so they do not identify a value of visual information.

## 6. Omniscient post-hoc upper bounds (common action set; outcome = local joint OK)

| Population | Set | Support | Upper bound | Best fixed arm | Selection gap [CI] |
|---|---|---:|---:|---:|---|
| natural | direct3 | 282 | 0.837 | 0.681 | 0.156 [0.115, 0.193] |
| natural | peek3 | 282 | 0.848 | 0.713 | 0.135 [0.095, 0.174] |
| natural | all6 | 282 | 0.862 | 0.713 | 0.149 [0.107, 0.189] |
| directed_nonoverlap | direct3 | 589 | 0.779 | 0.606 | 0.173 [0.144, 0.200] |
| directed_nonoverlap | peek3 | 589 | 0.783 | 0.662 | 0.121 [0.096, 0.148] |
| directed_nonoverlap | all6 | 589 | 0.817 | 0.662 | 0.154 [0.125, 0.185] |
| directed_full | direct3 | 667 | 0.792 | 0.627 | 0.165 [0.137, 0.192] |
| directed_full | peek3 | 667 | 0.793 | 0.676 | 0.117 [0.092, 0.142] |
| directed_full | all6 | 667 | 0.825 | 0.676 | 0.148 [0.120, 0.176] |
| union | direct3 | 871 | 0.798 | 0.630 | 0.168 [0.143, 0.191] |
| union | peek3 | 871 | 0.804 | 0.679 | 0.125 [0.102, 0.148] |
| union | all6 | 871 | 0.831 | 0.679 | 0.153 [0.127, 0.177] |

natural: family success counts {'at_least_one_success': 243, 'all_fail': 39, 'only_direct_success': 4, 'only_peek_success': 7, 'both_families_success': 232}; Direct 3-bit patterns {'111': 126, '011': 14, '000': 46, '101': 26, '010': 33, '100': 10, '110': 19, '001': 8}; Peek 3-bit patterns {'111': 129, '000': 43, '010': 40, '101': 27, '110': 18, '011': 14, '001': 5, '100': 6}; available-action-set Best-of-6 {'1': 243, '0': 40}.

directed_nonoverlap: family success counts {'at_least_one_success': 481, 'all_fail': 108, 'only_direct_success': 20, 'only_peek_success': 22, 'both_families_success': 439}; Direct 3-bit patterns {'100': 30, '111': 221, '010': 82, '110': 40, '000': 130, '101': 49, '001': 23, '011': 14}; Peek 3-bit patterns {'100': 17, '111': 237, '010': 89, '110': 36, '000': 128, '011': 28, '001': 18, '101': 36}; available-action-set Best-of-6 {'1': 482, '0': 109}.

union: family success counts {'at_least_one_success': 724, 'all_fail': 147, 'only_direct_success': 24, 'only_peek_success': 29, 'both_families_success': 671}; Direct 3-bit patterns {'111': 347, '011': 28, '000': 176, '100': 40, '010': 115, '110': 59, '101': 75, '001': 31}; Peek 3-bit patterns {'111': 366, '000': 171, '010': 129, '100': 23, '110': 54, '101': 63, '011': 42, '001': 23}; available-action-set Best-of-6 {'1': 725, '0': 149}.

The upper bound is an omniscient post-hoc local quantity on this cache. It does not trigger Proceed and is not realised information gain or whole-chain gain. Peek arms having different outcomes shows only a potential action-selection space; it does not show that new images can predict that difference.

Chain opportunity (Best-of-6 local joint OK over available actions): natural: {'chains': 100, 'has_local_opportunity_best6_joint_ok': 92, 'no_candidate_emitted': 4, 'candidates_no_local_opportunity': 4, 'chains_with_choice_changing_candidate': 72, 'note': 'zero-candidate chains mean rule A emitted no candidate; they are neither local success nor failure'}; directed_nonoverlap: {'chains': 187, 'has_local_opportunity_best6_joint_ok': 175, 'no_candidate_emitted': 2, 'candidates_no_local_opportunity': 10, 'chains_with_choice_changing_candidate': 142, 'note': 'zero-candidate chains mean rule A emitted no candidate; they are neither local success nor failure'}; directed_full: {'chains': 213, 'has_local_opportunity_best6_joint_ok': 198, 'no_candidate_emitted': 4, 'candidates_no_local_opportunity': 11, 'chains_with_choice_changing_candidate': 161, 'note': 'zero-candidate chains mean rule A emitted no candidate; they are neither local success nor failure'}; union: {'chains': 287, 'has_local_opportunity_best6_joint_ok': 267, 'no_candidate_emitted': 6, 'candidates_no_local_opportunity': 14, 'chains_with_choice_changing_candidate': 214, 'note': 'zero-candidate chains mean rule A emitted no candidate; they are neither local success nor failure'}.

First-failure-subtask local opportunities: natural: {'first_failure_subtask_candidates': 65, 'chains': 45, 'best6_local_joint_ok': {'0': 30, '1': 35}, 'best6_cur_ok': {'0': 26, '1': 39}, 'wording': 'local opportunity at the first-failure subtask; not a rescued chain'}; directed_nonoverlap: {'first_failure_subtask_candidates': 145, 'chains': 90, 'best6_local_joint_ok': {'1': 78, '0': 67}, 'best6_cur_ok': {'1': 87, '0': 58}, 'wording': 'local opportunity at the first-failure subtask; not a rescued chain'}; directed_full: {'first_failure_subtask_candidates': 161, 'chains': 99, 'best6_local_joint_ok': {'1': 86, '0': 75}, 'best6_cur_ok': {'1': 97, '0': 64}, 'wording': 'local opportunity at the first-failure subtask; not a rescued chain'}.

## 7. Peek perturbation (valid Peeks, `shared_peek_prefix`)

| Population | n | TCP return error mm (mean / median / P90 / max) | Block drift mm (mean / median / P90 / max) | Contact changed | Grasp label kept | Flips F to T / T to F |
|---|---:|---|---|---:|---:|---|
| natural | 283 | 17.56 / 15.98 / 21.03 / 83.89 | 6.09 / 0.22 / 18.00 / 93.90 | 87 | 283 | 12 / 3 |
| directed_nonoverlap | 589 | 17.09 / 16.01 / 20.83 / 153.17 | 6.21 / 0.28 / 16.87 / 83.76 | 148 | 589 | 39 / 4 |
| overlap | 78 | 16.62 / 15.50 / 20.34 / 65.79 | 6.67 / 0.45 / 19.83 / 44.78 | 18 | 78 | 2 / 1 |
| directed_full | 667 | 17.03 / 15.98 / 20.83 / 153.17 | 6.26 / 0.28 / 17.03 / 83.76 | 166 | 667 | 41 / 5 |
| union | 872 | 17.24 / 16.01 / 20.84 / 153.17 | 6.17 / 0.27 / 17.12 / 93.90 | 235 | 872 | 51 / 7 |

Independent flip check: {'expected': {'natural': {'F_to_T': 12, 'T_to_F': 3}, 'directed_nonoverlap': {'F_to_T': 39, 'T_to_F': 4}}, 'observed': {'natural': {'F_to_T': 12, 'T_to_F': 3}, 'directed_nonoverlap': {'F_to_T': 39, 'T_to_F': 4}}, 'match': True}. Field meanings: {'grasp_retained': 'gripper logic label equal before/after only', 'contact_changed': 'contact count changed only', 'max_block_drift_mm': 'max over blocks of start-to-end displacement', 'return': 'return motion does not imply full physical state restoration', 'flips': 'Oracle start->return flips are not visual information gain or recovery gain', 'strata': 'contact/flip/family strata are post-treatment or post-hoc; filtered differences are not purified visual effects'}.

## 8. Stay versus Return (60 pre-selected candidates)

- all_60: Stay OK at handoff 53/60 versus Return 52/60; paired {'stay1_return1': 50, 'stay1_return0': 3, 'stay0_return0': 5, 'stay0_return1': 2}; handed off 55 versus 55; mean current steps 52.4 versus 56.0; apex Oracle True 48 versus return Oracle True 47; Stay return-error fields missing 60.
- natural_30: Stay OK at handoff 26/30 versus Return 25/30; paired {'stay1_return1': 25, 'stay1_return0': 1, 'stay0_return0': 4}; handed off 27 versus 27; mean current steps 53.8 versus 64.0; apex Oracle True 24 versus return Oracle True 24; Stay return-error fields missing 30.
- directed_nonoverlap_30: Stay OK at handoff 27/30 versus Return 27/30; paired {'stay1_return1': 25, 'stay0_return1': 2, 'stay0_return0': 1, 'stay1_return0': 2}; handed off 28 versus 28; mean current steps 51.0 versus 48.0; apex Oracle True 24 versus return Oracle True 23; Stay return-error fields missing 30.

Stay = 5 steps out to the apex then continue; Return = 10 steps out and back then continue; remaining budget and physical state differ between the two; Stay has no next-task stage: no two-stage joint outcome is computed; Stay does not save return-error fields; they stay missing (never zero); no generalisation to Stay-Handoff or Stay-Repair.

## 8b. Cost breakdown per arm (main-table rows, mean environment steps)

| Population | Arm | Peek | Retreat | Recovery | Normal | Next | Total | FLOWER calls | Detector calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| natural | direct_continue | 0.0 | 0.0 | 0.0 | 66.7 | 71.7 | 138.4 | 14.5 | 13.8 |
| natural | direct_handoff | 0.0 | 0.0 | 0.0 | 0.0 | 95.4 | 95.4 | 10.3 | 9.5 |
| natural | direct_repair | 0.0 | 4.0 | 19.0 | 57.1 | 62.8 | 143.0 | 15.3 | 13.7 |
| natural | peek_continue | 10.0 | 0.0 | 0.0 | 69.4 | 67.8 | 147.2 | 15.3 | 13.7 |
| natural | peek_handoff | 10.0 | 0.0 | 0.0 | 0.0 | 94.6 | 104.6 | 10.3 | 9.5 |
| natural | peek_repair | 10.0 | 4.0 | 18.8 | 53.2 | 67.0 | 153.0 | 15.4 | 13.8 |
| directed_nonoverlap | direct_continue | 0.0 | 0.0 | 0.0 | 76.3 | 77.8 | 154.1 | 16.1 | 15.4 |
| directed_nonoverlap | direct_handoff | 0.0 | 0.0 | 0.0 | 0.0 | 99.5 | 99.5 | 10.8 | 9.9 |
| directed_nonoverlap | direct_repair | 0.0 | 4.0 | 19.2 | 68.2 | 81.5 | 172.8 | 18.3 | 16.7 |
| directed_nonoverlap | peek_continue | 10.0 | 0.0 | 0.0 | 80.3 | 76.0 | 166.3 | 17.3 | 15.6 |
| directed_nonoverlap | peek_handoff | 10.0 | 0.0 | 0.0 | 0.0 | 97.9 | 107.9 | 10.6 | 9.8 |
| directed_nonoverlap | peek_repair | 10.0 | 4.0 | 19.0 | 62.4 | 80.1 | 175.5 | 17.6 | 16.0 |
| union | direct_continue | 0.0 | 0.0 | 0.0 | 73.2 | 75.8 | 149.0 | 15.5 | 14.9 |
| union | direct_handoff | 0.0 | 0.0 | 0.0 | 0.0 | 98.2 | 98.2 | 10.6 | 9.8 |
| union | direct_repair | 0.0 | 4.0 | 19.1 | 64.6 | 75.4 | 163.1 | 17.4 | 15.7 |
| union | peek_continue | 10.0 | 0.0 | 0.0 | 76.8 | 73.3 | 160.1 | 16.6 | 15.0 |
| union | peek_handoff | 10.0 | 0.0 | 0.0 | 0.0 | 96.8 | 106.8 | 10.5 | 9.7 |
| union | peek_repair | 10.0 | 4.0 | 19.0 | 59.4 | 75.9 | 168.2 | 16.9 | 15.3 |

Each arm carries only its own Peek; the shared Peek prefix is counted once in the ledger and never added to Direct arms. No weighted cost is formed. FLOWER calls are recorded policy invocations, not a count of diffusion samples, and collection wall time includes replay, reset and simulation, so it is not deployment latency.

GPU recovery evidence for the Directed run is cited, not re-queried: `outputs/gate1b_directed_187/runs/run20261218T075814Z_wrapper_evidence.json`. Container PIDs (holder) and NVML compute-app PIDs live in different PID namespaces, so they are linked by memory and UUID, not by PID equality.

## 9. Uncertainty and limits

Chain-clustered percentile bootstrap, B=2000, seed 0. These settings are new in this round. Sampled chains are weighted by multiplicity, and zero-denominator replicates are reported as invalid. No cross-population difference interval is computed, because Natural and full Directed share 26 chains. Strata report numerators and denominators only. Chain-equal rates are restricted to chains with comparable rows. Zero-candidate chains are neither local success nor failure.

## 10. Validation

| Check | Passed |
|---|---|
| gate1a_chain_sha_vs_manifest | True |
| natural_keys_recomputed_eq_disk | True |
| directed_keys_recomputed_eq_disk | True |
| natural_directed_disjoint | True |
| directed_index_recomputed_eq_workset | True |
| early_natural_atoms_identified | True |
| population_counts | True |
| pre_declared_denominators | True |
| budget_boundaries | True |
| common_executable_subset_871 | True |
| lineage | True |
| five_other_core_files_identical_across_commits | True |
| peek_npz_png_vs_records | True |
| camera_inventory | True |
| prefix_rgb_static_vs_gate1a_all_arms | True |
| no_future_label_leakage_mutation | True |
| repair_alias_counted_once | True |
| last_task_vs_next_not_run_distinct | True |
| missing_raw_fields_not_coerced | True |
| upper_bound_ge_fixed_arms_same_support | True |
| stay_return_60_pairs | True |
| bootstrap_multiplicity_and_zero_denominator | True |
| cpu_only | True |
| protected_inputs_unchanged | True |
| no_fatal_issues | True |

