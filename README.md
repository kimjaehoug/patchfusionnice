# Measurement-level re-observation for ICU mortality models

Code for the manuscript submitted to the *Journal of Medical Systems*: a mortality model is trained on MIMIC-IV 3.1 after its
records are re-observed at the measurement rates of a target hospital, using only unlabeled target records. Evaluation uses
eICU-CRD 2.0 and four Hallym University hospitals.

## Data

No data, predictions or trained weights are included. MIMIC-IV and eICU-CRD require PhysioNet credentialing and a data use
agreement; raw files, derived tables and predictions must stay on credentialed, institution-controlled machines (`data/`,
`results/` and `logs/` are git-ignored).

Hallym patient-level data and the code that extracts them from the institutional database are restricted. Steps that need Hallym
records are marked **[H]** below and cannot be run without them. The eICU-CRD steps need only the two public databases.

## Main files

| File | Content |
|---|---|
| `src/extract_mimic.py`, `src/extract_eicu.py` | cohort and hourly long table from the raw CSV files (DuckDB) |
| `src/build_dynamic.py` | dynamic-landmark samples (12 to 72 h, 48-hour look-back, 22 variables) |
| `src/obsprofile.py` | label-free observation profile and re-observation: `imagine_two` (three-scale), `imagine_rate` (rate-level), `imagine_naive` (entry-wise masking) |
| `src/models.py`, `src/train.py` | model (`hpf_noq`, 3.32 million parameters) and training; the target is set by `cfg["profile"]` |
| `src/jobs_*.txt`, `scripts/*.tsv` | run configurations (run name, seed, settings) |

## Reproduction

Python 3.12; versions are pinned in `requirements.txt`. All commands are run from `src/`. Results are written to `results/*.json`.
The extraction scripts default to a 12-hour window; the manuscript uses 12--72-hour landmarks, so step 1 sets `PF_HOURS=72`.

### 1. Data

```bash
pip install -r requirements.txt
mkdir -p data results/rev results/preds logs/train paper/notes
cd src
export MIMIC_DIR=/path/to/mimic-iv-3.1 EICU_DIR=/path/to/eicu-collaborative-research-database-2.0
PF_HOURS=72 PF_SUFFIX=72 python extract_mimic.py
PF_HOURS=72 PF_SUFFIX=72 python extract_eicu.py
python build_dynamic.py mimic
python build_dynamic.py eicu
```

`extract_eicu.py` no longer falls back to the discharge weight when norepinephrine doses are converted, because that weight is
recorded after the stay. The tables were computed before this change. Rebuilding the affected inputs (10 stays) and re-evaluating
the six main models changed no AUROC, AUPRC, O/E, between-model difference or CI limit by more than 0.0001
(`rev_weight_reeval.py`; Section S24 of Online Resource 1). The models were not retrained.

### 2. Training

`run_queue.py` runs each line of a job file through `train.py` and skips runs that are already finished.

```bash
python run_queue.py jobs_wide.txt    --parallel 1 --gpu 0   # source-only backbone, seeds 2-4
python run_queue.py jobs_wideE.txt   --parallel 1 --gpu 0   # three-scale, eICU-CRD target, seeds 2-4
python run_queue.py jobs_wideH.txt   --parallel 1 --gpu 0   # three-scale, Hallym target, seeds 2-4 [H]
python run_queue.py jobs_Wfull.txt   --parallel 1 --gpu 0   # seeds 5-6, generic, reweighting, selection-only, controlled ablations
python run_queue.py jobs_rev3_g0.txt --parallel 1 --gpu 0   # rate-level, Hallym target [H]
python run_queue.py jobs_rev3_g1.txt --parallel 1 --gpu 0   # rate-level, eICU-CRD target
```

A single run, for example rate-level re-observation towards the low-testing eICU-CRD hospitals:

```bash
python train.py --tag W_thinE_s2 --model hpf_noq --seed 2 --n_folds_run 1 --max_epochs 40 --cfg \
  '{"data":"_dyn","bs":1024,"avail":true,"patience":6,"enc":{"dynpatch":true,"dyn_mode":"hard","clean":true,"lstm_h":256},"profile":{"target":"eicu_dyn:low:sites","simple":true}}'
```

| Run name | Model |
|---|---|
| `W_base`, `W_gen` | source-only backbone, generic training |
| `W_propE`, `W_propH` | three-scale re-observation (eICU-CRD, Hallym) |
| `W_thinE`, `W_thinH` | rate-level re-observation (eICU-CRD, Hallym) |
| `W_rwE/H`, `W_selE/H` | importance reweighting, selection-only |
| `W_propTE/H` | three-scale, target profiles only (`jobs_tfrac_*.txt`, `jobs_tfrac56_*.txt`) |

Other job files: `jobs_naive_*.txt` (entry-wise masking), `jobs_ss_*.txt` (constructed targets), `jobs_dmgsel*.txt` (selective
re-observation), `jobs_rev_quick.txt` and `jobs_rev_full.txt` (domain-adversarial training, earlier-period profile, profile
refinement, completed extract), `jobs_rev_pool.txt`, `jobs_rev_absent.txt` (pooled and absent-only profiles). LightGBM:
`train_lgbm_dyn.py --seed S` and `train_lgbm_reobs.py --seed S --target E|H --arm three|rate`.

### 3. Evaluation

The evaluation scripts report eICU-CRD and Hallym results together, so most of them expect both sets of predictions **[H]**.

| Result | Script |
|---|---|
| Table 1 | `table1_aggregates.py` |
| Damage diagnosis | `damage_eval.py WX damage_W.json` |
| Main comparison (date-based death-time rule) | `formal_summary.py --wide` |
| Hallym estimates with drawn death times, alerts, calibration, seed resampling (S21, S25) | `clinical_utility.py`, then `rev_main_eval.py` |
| Three-scale versus rate-level; target profiles only (S3, S4) | `tfrac5_eval.py`, `rev3_eval.py`, `selslope_eval.py`, `rule_eval.py` |
| Fidelity of re-observed records (S5) | `c2st_fidelity.py`, `profile_refine_fidelity.py` |
| Re-observed records with LightGBM | `lgbm_reobs_eval.py` |
| Constructed targets (S10) | `build_semisynth.py`, `semisynth_eval.py` |
| Damage-guided selection (S11) | `damage_rank.py`, `damage_greedy.py`, `dmgsel_eval.py`, `dmgsel_eval2.py` |
| Domain-adversarial training (S15) | `dann_eval.py`, `dann_full_eval.py` |
| Earlier-period profile and refinement (S16, S17) | `hallym_period.py`, `temporal_eval.py`, `full_temporal_refine_eval.py` |
| Subgroups (S18) | `subgroup_eval.py` |
| Monitoring-derived death times in eICU-CRD (S19) | `eicu_deathtime_extract.py`, `proxy_label_eval.py` |
| Death-time sensitivity, pooled and absent-only profiles (S21) | `time_sens_eval.py`, `rev_time_sens_rate.py`, `rev_pool_absent_eval.py` |
| Patients older than 80 years (S22) | `rev_hallym_age_eval.py` |
| Recalibration, NEWS2-like score, APACHE IVa (S23) | `rev_baselines.py` |
| Weight, treatment-limitation and tertile checks (S24) | `rev_eicu_checks.py`; re-evaluation without the discharge weight: `rev_weight_reeval.py --corrected ROOT_WITH_NEW_EXTRACT --work DIR` |
| Documented death times, calendar-day outcome (S26) | `rev_deathtime_defense.py`, `rev_note_deathtime_eval.py` |
| Completed Hallym extract (S27) | `rev_extract_completion_fill.py`, `rev_extract_completion_eval.py`, `rev_extract_completion_print.py` |
| Held-out eICU-CRD hospitals (S28) | see below |
| Backbone without observation indicators (S29) | see below |
| Fine-tuning with labeled patients (S30) | `rev_finetune_eval.py` |
| Consistency checks of reported numbers | `rev_number_checks.py` |
| Figures | `fig1_joms.py`, `PF_JOMS=1 table_figures.py OUT_DIR`, `thin_utility.py`, `utility_joms.py` |

The evaluation script of the entry-wise masking comparison (S9) is not in this repository; the training code and configurations are.

```bash
# S28: split the low-testing hospitals, re-select the design on one half, evaluate on the other
python rev_heldout_split.py
for i in $(seq 1 $(wc -l < ../scripts/rev_heldout_sel.tsv));   do bash ../scripts/rev_heldout_run.sh rev_heldout_sel.tsv $i;   done
python rev_heldout_eval.py sel
for i in $(seq 1 $(wc -l < ../scripts/rev_heldout_final.tsv)); do bash ../scripts/rev_heldout_run.sh rev_heldout_final.tsv $i; done
python rev_heldout_eval.py final

# S29: mask and availability channels set to zero
for i in $(seq 1 $(wc -l < ../scripts/rev_nm_jobs.tsv)); do bash ../scripts/rev_nm_run.sh rev_nm_jobs.tsv $i; done
python rev_nomask_eval.py
```

The order in which the analyses were run relative to the design freeze is given in Table 2 of the manuscript.

### 4. Paper tables and figures

Every main output is produced from the predictions of steps 1--3 by the commands below.

| Paper table | Content | Producing command(s) |
|---|---|---|
| Table 1 | Cohort, outcomes, baseline characteristics | `table1_aggregates.py` |
| Table 2 | Order of analyses relative to the design freeze | written by hand; no script |
| Table 3 | Main comparison, five-seed ensembles, date-based death-time rule | `formal_summary.py --wide` |
| Table 4 | Primary Hallym estimates with death-time draws | `clinical_utility.py`, then `rev_main_eval.py` |
| Table 5 | Re-observation vs entry masking; constructed targets; LightGBM | entry-masking runs (S9; training code only); `build_semisynth.py` + `semisynth_eval.py`; `train_lgbm_dyn.py` / `train_lgbm_reobs.py` + `lgbm_reobs_eval.py` |
| Table 6 | Three-scale vs rate-level by target (S3--S4) | `tfrac5_eval.py`, `rev3_eval.py`, `selslope_eval.py`, `rule_eval.py` |
| Table 7 | Alerts at the fixed 10% threshold (S21, S25) | `clinical_utility.py`, then `rev_main_eval.py` |
| Table 8 | Additional comparators and sensitivity analyses (S22--S30) | per row: `rev_hallym_age_eval.py`, `rev_baselines.py`, `rev_eicu_checks.py`, `rev_pool_absent_eval.py`, `rev_nomask_eval.py`, `rev_heldout_split.py` + `rev_heldout_eval.py`, `rev_deathtime_defense.py`, `rev_note_deathtime_eval.py`, `rev_extract_completion_*.py`, `time_sens_eval.py`, `rev_time_sens_rate.py`, `subgroup_eval.py`, `rev_finetune_eval.py` |

Figures: Fig. 1 `fig1_joms.py`; Figs. 2--4 `PF_JOMS=1 table_figures.py`; Fig. 5 `thin_utility.py`, `utility_joms.py`.

## Earlier experiments

The repository also holds scripts and job files of earlier experiments that the manuscript does not report (for example
`build_tensor.py` with `jobs_phase1.txt`, the hour-12 design).
