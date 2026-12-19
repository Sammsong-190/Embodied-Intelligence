# Gate 1B M1 CPU analysis specification v1

Status: written before the main results were computed. Every number in `outputs/gate1b_m1_analysis/` must follow the definitions below. Any deviation is listed in the report as a deviation. Every diagnostic in this round is **development-side exploratory analysis**. It does not train a selector, cross-fit a policy, run a simulator, initialise CUDA, or start Gate 2 / M2 / Union work.

## 0. Inputs (read-only) and isolation

- Configuration: `configs/gate1_train_287.json` (`sets.natural_ids`, `sets.directed_ids`) and `configs/gate1b_frozen_spec.json` (`candidate_rule`).
- Sealed chains: `outputs/gate1a_287/chains/*.json` and `outputs/gate1a_287/chain_sha256_manifest.json`.
- Natural atoms: `outputs/gate1b_natural_100/candidates/*.json`, `peek_obs/`, `candidate_sha256_manifest.json`, `repair_7b579d1_manifest.json`, `impact_scan.json`, `legacy_7b579d1_atoms/` (manifests, receipts and pre-repair summary), and `summary*.json`.
- Directed atoms: `outputs/gate1b_directed_187/candidates/*.json`, `peek_obs/`, `workset.json`, `diagnostic_subset.json`, `cpu_precheck.json`, `summary*.json`, `candidate_sha256_manifest.json` and `runs/`.
- Git object store, used only for source-file hashes at historical commits.
- The `docs/` protocol files are read only as protected inputs.
- Annotation language map: `smoke_flower_calvin.load_annotations()`. This is a YAML read only.

The analysis never opens Gate-Dev, Locked-Test, calibration splits, detector weights or model weights. Workset recomputation calls the frozen `list_rule_a_candidates` from the core batch module. That import is allowed to import torch on CPU, and the run asserts `torch.cuda.is_initialized() is False` and that `pybullet` is never imported. A protected-input SHA256 snapshot is taken before and after the analysis and must be identical.

## 1. Populations and candidate identity

- Candidate key: `(chain_id, subtask_index, t_phys)`. Each key has exactly one physical atom.
- Natural index: `candidate.natural_candidate_index`, recomputed as config `natural_ids` order, then `subtask_index`, then `t_phys`. It must equal the stored value.
- Directed index: `directed_candidate_index` from `outputs/gate1b_directed_187/workset.json`, recomputed the same way over `directed_ids` minus `natural_ids`.
- Population membership flags on each asset row are `in_natural`, `in_directed_nonoverlap`, `in_overlap`, `in_directed_full` and `in_union`. Overlap atoms are the Natural atoms. Full Directed reuses them and keeps their Natural index; the Directed index is null for them.
- Expected counts, which must be recomputed from key sets:

| Population | Chains | With candidates | Zero | Candidates | Valid Peek |
|---|---:|---:|---:|---:|---:|
| Natural | 100 | 96 | 4 | 283 | 283 |
| Directed non-overlap | 187 | 185 | 2 | 591 | 589 |
| Overlap | 26 | 24 | 2 | 78 | 78 |
| Directed full | 213 | 209 | 4 | 669 | 667 |
| Union | 287 | 281 | 6 | 874 | 872 |

  Valid Peek follow-up references total 2616 (3 per valid Peek). Peek-and-Stay covers 60 distinct chains.
- The zero-candidate chains mean only that rule A emitted no candidate. They are never counted as local success or failure.

## 2. Lineage

There are three data lineages, and each atom row carries `lineage_group`:

1. `natural_kept_246`: Natural atoms not touched by the repair. Run-level evidence splits this group into sub-lineages.
   - `natural_kept_early_769036b` (2 atoms). The first GPU launch ran at HEAD `769036b` (source bound at `8995dfd`, source digest `101d3a7d…`). It completed 2 atoms before it was stopped (exit 143). The resumed run then reported `skipped_existing=2`.
   - `natural_kept_4444969` (244 atoms). These come from the resumed run at `4444969` (source digest `3dc2c4e9…`).
2. `natural_repair_37`: atoms rewritten at `3f895a4` (source digest `2ab06501…`). These atoms carry `repair_*` fields.
3. `directed_591`: atoms with atom-level `run_provenance` (code `a32587c`, run HEAD `c8c2e1e`, source digest `f41c917d…`).

Natural atoms do not store run provenance. Their identity is marked `linked_by_run_level_evidence`, and the evidence paths are recorded. No uniform source digest is invented for all 874 atoms.

Core-file hashes are listed per commit (`769036b`, `4444969`, `3f895a4`, `a32587c`, `c8c2e1e`) from the Git object store. The known behaviour difference lives in `gate1b_4chain_gpu_batch.py`, which changed how `n_sub` and the next task are resolved:

| Commit | `n_sub` | Next task name and language |
|---|---|---|
| `769036b` | `len(sequence)` | `subtasks[si+1]` (raises for truncated candidates) |
| `4444969` | `len(subtasks)` | `subtasks[si+1]` (truncated candidates silently stop) |
| `3f895a4` and later | `len(sequence)` | `sequence[si+1]` plus `annotations[name][0]` |

The affected condition is `si+1 == len(subtasks) < len(sequence)`. Required checks:

- (a) The affected set over the Natural keys equals the 37 repair manifest keys exactly.
- (b) No retained atom satisfies the condition.
- (c) For every retained atom with a next task, `subtasks[si+1].name == sequence[si+1]` and `subtasks[si+1].lang == annotations[name][0]`. This makes the next-task name and language comparable across versions.
- (d) The SHA256 of each retained atom equals the pre-repair manifest. Each repaired atom's legacy file matches `legacy_atom_sha256`.

## 3. Arms

The decision arms are `direct_continue`, `direct_handoff`, `direct_repair`, `peek_continue`, `peek_handoff` and `peek_repair`. `shared_peek_prefix` is a shared treatment prefix, used only for perturbation fields and for the definition of a valid Peek. It is never a decision arm. `peek_and_stay` is a diagnostic arm used only in §9.

### 3.1 Availability and execution fields (per candidate × arm)

Let `rem = 360 - t_phys`.

| Field | Meaning and source |
|---|---|
| `peek_budget_available` | `rem >= 10`. Applies to Peek arms only. |
| `peek_executed` | The arm's own Peek record has `physical_steps == 10` and `I_peek` is not null. |
| `valid_peek_candidate` | The `shared_peek_prefix` Peek executed. Applies to the whole candidate. |
| `current_budget_after_entry` | `rem - peek_steps`. |
| `current_continuation_steps` | `env_steps` of `continuation`, or of `repair_recovery` for Repair arms. Zero for Handoff arms. |
| `repair_started` | `repair_used_after == 1`. |
| `repair_retreat_steps` | Repair retreat steps. |
| `repair_recovery_steps` | Repair recovery steps (§6). |
| `repair_blocked_at_limit` | `repair_skipped_at_limit`. |
| `cur_handed_off`, `ran_next_subtask`, `cur_reached_phys_limit` | See §5. |
| `arm_status` | One of the statuses listed below. |

`arm_status` values:

- `executed`: the defining operation ran.
- `executed_budget_exhausted_after_peek`: the Peek ran, and no current-task step remained for Continue or Repair.
- `handoff_without_peek_insufficient_budget`: a `peek_handoff` with `rem < 10`.
- `not_executable_no_current_budget`: Continue or Repair at `rem == 0`.
- `not_executable_peek_insufficient_budget`: `peek_continue` or `peek_repair` with `rem < 10`.
- `unidentifiable`: a required field is missing.

No single `eligible` boolean is used.

### 3.2 Denominators (pre-declared)

| Measure | Expected | Rule |
|---|---:|---|
| `direct_handoff` recorded | 874 | All candidates. |
| `direct_continue` / `direct_repair` with current budget | 872 | `rem > 0`. |
| Valid Peek | 872 | Shared Peek executed. |
| `peek_continue` / `peek_repair` with post-Peek current budget | 871 | Valid Peek and `rem - 10 > 0`. |

- **Main table (scheduled candidates).** Each arm uses its executed rows. A Peek arm's main row set is the valid-Peek candidates, and this keeps the Natural `t=350` case. For that case, budget exhaustion is a treatment outcome: no handoff happens, the arm is at the limit, and `cur_ok_at_handoff=False`, flagged `budget_exhausted_after_peek`.
- **No-Peek rows.** The two Directed `t=360` `peek_handoff` rows, which hand off without a Peek, are reported separately and never enter Peek contrasts.
- **Common executable subset.** These are candidates where all six arms have status `executed` (expected 871). This is reported in addition to the main table, never instead of it.

## 4. Oracle sources and type rules

Every required Oracle value is type-checked:

- `True` or `False` is used as is.
- `None` or a missing value is `unknown` and recorded with a reason.
- A non-boolean value is an error.

`bool(x)` is never applied to a raw Oracle field.

## 5. Local outcomes

### 5.1 Current task

**`cur_handed_off`**

- Handoff arms: `True` when the arm executed, by definition of the action.
- Continue and Repair arms: `continuation.handoff is not None`.

**`cur_ok_at_handoff`**

| Arm | Value |
|---|---|
| `direct_handoff` | The sealed Gate 1A block of the current subtask with `t_phys == t_cand`, field `oracle_last`. |
| `peek_handoff`, valid Peek | The arm's own `peek.oracle_after_return`. It is cross-checked against `shared_peek_prefix`. |
| `peek_handoff`, no Peek (`t=360`) | The sealed `oracle_last` at `t_cand`. It is labelled `no_peek_executed` and excluded from every valid-Peek result. |
| Continue / Repair with a handoff | `oracle_at_handoff` of the continuation. It is cross-checked as follows: the handoff block has `detector_first_trigger=True`, its `oracle_last` equals `oracle_at_handoff`, and `handoff.t == block.t_det`. |
| Executed without a handoff (including budget exhausted after a Peek) | `False`. |
| Not executable | `None`, with the status kept. |

**Other current-task fields**

- `cur_reached_phys_limit`: the arm record's current-task `t_phys == 360`.
- `cur_handoff_at_phys_limit`: handed off and the current-task `t_phys` at handoff is `== 360`.
- `recorded_truncated_by_360`: raw `continuation.truncated_by_360`. It is null for Handoff arms. It is reported separately from `cur_reached_phys_limit`.

**Ever-observed Oracle**

`cur_observed_ever_oracle` uses only true-path evidence:

1. Sealed current-subtask blocks with `t_phys <= t_cand`, using `oracle_steps`.
2. The branch's own Peek observations (`oracle_before_peek`, `oracle_at_apex`, `oracle_after_return`).
3. The branch's own post-candidate continuation blocks (`oracle_steps`).

The following are never used:

- Sealed blocks after `t_cand`.
- Earlier subtasks.
- Other arms.

`cur_ever_oracle_observation_complete` is `True` only when every physical step of the current task on that path has an Oracle observation. It is `False` when any of these occur:

- Peek steps (3 of 10 observed).
- Repair retreat steps.
- A recorded continuation tail (`tail_physical_steps > 0`, no per-step Oracle saved).

**`cur_event`** (mutually exclusive)

| Event | Condition |
|---|---|
| `ok_at_handoff` | Handed off and the Oracle is true at handoff. |
| `ever_ok_handoff_after_lapse` | Handed off, not OK at handoff, observed True earlier. |
| `handoff_never_observed_ok_complete` | Handed off, not OK, never observed True, observation complete. |
| `handoff_never_observed_ok_incomplete` | Handed off, not OK, never observed True, observation incomplete. |
| `ever_ok_no_handoff_timeout` | No handoff, observed True. |
| `observed_terminal_failure` | No handoff, never observed True, observation complete. |
| `insufficient_observation` | No handoff, never observed True, observation incomplete. |
| `not_executable` | The arm did not execute. |

`never_succeeded` is asserted only by the `_complete` variants.

### 5.2 Next task and two-stage outcome

- `has_next = si + 1 < len(sequence)`.
- `ran_next_subtask` comes from `termination.ran_next_subtask` and must agree with whether `next_subtask` is present.
- `next_status` is one of:
  - `no_next_task_last_in_sequence`
  - `ran_next`
  - `next_not_run_no_current_handoff`
  - `next_not_run_truncated_at_360`
  - `not_executable`
- `next_handed_off` is `next_subtask.handoff is not None`. `next_ok_at_handoff` is `next_subtask.oracle_at_handoff` when handed off, `False` when the arm ran the next task without a handoff, and `None` when the next task did not run.
- **Conditional next rate.** Among rows that ran the next task: `next_ok_at_handoff`.
- **Unconditional next event.** Among executed non-last rows: `ran_next AND next_ok_at_handoff`.
- **`local_joint_ok`.**
  - Last task: `cur_ok_at_handoff`.
  - Otherwise: `cur_ok_at_handoff AND ran_next AND next_ok_at_handoff`.
  - Any required unknown makes it `None`. It is never defaulted to `False`.

These are single-point local counterfactual cache results. They are never composed into a full autonomous-policy success rate.

## 6. Cost per arm (one candidate action)

**Physical steps**

| Component | Definition |
|---|---|
| `peek_steps` | 10 for an executed Peek arm, otherwise 0. |
| `repair_retreat_steps` | Retreat steps. |
| `repair_recovery_steps` | `min(repair_recovery.env_steps, 30)`. |
| `current_normal_steps` | Continuation steps (Continue arms) or `repair_recovery.env_steps - recovery` (Repair arms). |
| `next_steps` | `next_subtask.env_steps`. |
| `arm_total_steps` | The sum of the five components above. |

- `repair_recovery` and `repair_continuation` are aliases of one record and are counted once.
- `ledger_quarters` is cumulative across arms and is never used as an arm cost.
- An arm carries only its own Peek, never the shared-prefix replica or other arms' Peeks. As a consistency check, the six arm totals plus the shared Peek steps must equal `expansion.ledger.env_steps_total`.

**Compute**

- `flower_calls_recorded` is the sum of recorded `flower_inferences` over the continuation and next records. It is a mix of encode-only and encode+sample calls and is not called "diffusion samples".
- `detector_calls` is the sum of `detector_inferences`.
- Peek feature extraction (`valid_token_mean` on the apex and return) is not in the ledger. Its coverage is reported from the presence of `valid_token_mean`.
- `wall_seconds` is collection overhead: it includes replay, reset and simulation. It is not deployment latency.

No cost weights and no weighted total score are introduced.

## 7. Fixed arms, paired contrasts and omniscient upper bound

**Pre-declared binary outcomes**

- `cur_ok_at_handoff` (secondary).
- `local_joint_ok` (primary for upper bounds).
- `next` metrics as defined in §5.2.

**Fixed-arm summaries.** For each population and arm, report the numerator, the denominator, the unknown count and the status counts.

**Paired contrasts.** `peek_X − direct_X` for X ∈ {continue, handoff, repair}, on two supports:

- S1: candidates with a valid Peek where both arms have defined outcomes. This includes the Natural `t=350` case.
- S2: the common executable subset.

Each contrast lists the common keys, chain count and pair count. It is called the total intervention difference of the current implementation: lift, return, time advance, budget use, re-observation and action-cache reset. It is not a value of visual information.

**Upper bounds**, on the same support as the fixed-arm means they are compared with:

- Best-of-3 Direct, Best-of-3 Peek and Best-of-6.
- The selection gap: `mean_c max_a Y` minus `max_a mean_c Y`.
- Bit-pattern counts (Direct 3-bit, Peek 3-bit, at least one success, all fail, only Direct, only Peek).

Two variants are computed:

- (i) A per-candidate available action set. Unknowns are kept: a known `True` gives 1; all known `False` with no unknown gives 0; otherwise the result is unknown and counted.
- (ii) The fixed common action set on S2.

The upper bound never triggers Proceed and is never called realised information gain or whole-chain gain. Failure-chain first-failure-subtask results are described as local opportunities.

## 8. Units and uncertainty

- **Candidate-weighted rates.** Event rate over the cached candidates.
- **Chain-equal rates.** The mean over chains of the per-chain rate, restricted to chains with at least one defined row.
- **All-chain opportunity table.** Three categories:
  - Chains with at least one candidate where at least one decision arm has `local_joint_ok=True`.
  - Chains with candidates but none.
  - Chains with no candidate emitted.
- **Bootstrap.** Clustered bootstrap over unique `chain_id`. Settings: B=2000, seed 0, percentile 95% interval. These settings are new in this round.
  - The sampling frame is all chains in the population, including zero-candidate chains, which contribute zeros to both numerator and denominator.
  - Sampled chains are weighted by multiplicity, using a count matrix rather than a set.
  - A replicate whose denominator is 0 is invalid. The invalid count is reported and that replicate is never treated as a zero result.
  - Paired contrasts and upper-bound gaps resample the same chains for all arms on the shared support.
  - Intervals with fewer than 10 chains or fewer than 30 rows in the denominator are flagged as limited.
- **Cross-population differences.** Natural and full Directed share 26 chains. No cross-population difference interval is computed in this round.
- **Strata.** Task family is the first underscore token of the current task name (close, lift, move, open, place, push, rotate, stack, turn, unstack). Failure strata use the sealed `failure_mode` and the first-failure position (before, at and after the first-failure subtask, and chains without failure). Strata report numerators and denominators only; no significance tests.

## 9. Peek perturbation and Stay/Return

**Perturbation.** Over valid Peeks per population, using `shared_peek_prefix` fields:

- TCP return position and orientation error.
- `max_block_drift_mm` and orientation, as start-to-end maxima.
- `contact_changed`, a count change only.
- `grasp_retained`, a gripper-label equality only.
- Oracle (before, apex, return) patterns and start-to-return flips.
- First-failure strata and task family.
- The Top-10 TCP return errors.

Thresholds such as 80 mm are post-hoc descriptive strata only. They are never exclusions or gates.

**Stay/Return.** Pair `peek_and_stay` with `peek_continue` on the 60 pre-selected candidates. Compare:

- Current handoff, `cur_ok_at_handoff` and current-task steps.
- The apex Oracle against the return Oracle.
- The saved perturbation fields. Stay's missing return fields stay missing.

Remaining-budget and state differences are disclosed. Stay has no next stage and no joint outcome, and nothing is generalised to Stay-Handoff or Stay-Repair.

## 10. Validation (written to `validation.json`, all must pass to publish)

1. Every arm's `prefix_rgb_static_sha256` equals the sealed block at `t_cand`.
2. A camera-field inventory: only the static prefix hash is stored per arm, while the Peek and block records hold both cameras.
3. For every valid Peek: the NPZ keys, shapes, dtypes (float64 for every field, matching the collector's `np.asarray` of record lists) and finiteness, and equality with the last-writer record (`I_peek`/`I_return` grids, `robot_obs`, `valid_token_mean`), plus PNG pixel hashes.
4. Dimension and type checks.
5. Atom SHA256 against the manifests, candidate identity and lineage linkage.
6. The three budget boundaries and their Oracle sources.
7. No future leakage, shown by a mutation test (§5.1).
8. The Repair alias counted once.
9. The last-task status kept distinct from next-not-run.
10. Missing raw fields never coerced to False or 0.
11. Paired support, bootstrap multiplicity and zero-denominator handling.
12. Every upper bound ≥ the corresponding fixed arm on the same support.
13. The protected input snapshot is unchanged.
14. `cuda_initialized=false` and no simulator module is imported.

A failure writes `validation_failed.json` and no success report.
