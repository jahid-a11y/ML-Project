# DENGUESENSE AI — PROJECT EXECUTION BLUEPRINT

**Governing policy:** [DengueSense Research Operating System](./DENGUESENSE_RESEARCH_OPERATING_SYSTEM.md)\
**Official project title:** An Explainable Machine Learning-Based Dengue Risk Prediction and Clinical Decision Support System\
**Course / Instructor / Group:** `CSE431` — Machine Learning | Instructor: `Shahriar Shakil` | **Group 6** | **Final Deadline:** `Friday, 11 December 2026` *(Exact submission clock time remains `OPEN` in `D03`)*\
**Team roster:** `M1` Rakib Mondol (`232-15-146`), `M2` Jahidul Islam (`232-15-258`), `M3` Sumaiya Islam Trisha (`232-15-700`), `M4` Sanzida Akter Nupur (`232-15-759`), `M5` Abdur Rahman Nayeem (`232-15-143`)\
**Planning state:** `S01`–`S02` actively executing (`01 Dec 2026`); public repository `https://github.com/jahid-a11y/ML-Project.git` connected; Mendeley provenance `10.17632/t2h5528tc4.1` verified.\
**Scope:** 50 focused execution steps across eight stages (`S01`–`S07` coursework finishing `11 Dec 2026` + `S08` optional post-course publication track).\
**Authoritative inputs:** `Untitled document.pdf` (pp. 1–4, detailed course requirements) and read-only audit of `Dengue_Raw_Research_Data_v1.csv` (`1,018` rows × `23` columns; SHA-256 `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`).\
**Template alignment:** Structured to mirror the governance rigor of the shared `BREASTWISE_*` reference templates while customized completely for mixed-type, bilingual Dengue symptom screening data and `Untitled document.pdf` deliverables.\
**Version / date:** `v1.2.0` / `2026-12-01`

## How to use this blueprint

1. Start at `STEP-001` and progress sequentially through prerequisite gates (`G01`–`G08`). A checklist or written plan is never proof that an experiment or deliverable was executed.
2. The Operating System defines data rules, industry boundaries, model/metric standards, and quality gates; this Blueprint defines the concrete step-by-step execution procedure and team handoffs.
3. Because team roster (`D01`), milestone calendar (`D03`), dataset provenance (`D04`), and GitHub remote (`D14`) were not supplied in `Untitled document.pdf`, mark unknown metadata `OPEN` until confirmed in `S01`–`S02`—never copy names, dates, or WDBC facts from the `BREASTWISE_*` reference files.
4. At every work session, log STEP ID, date, actual owner, reviewer, artifact/commit hash, verification evidence, decision/deviation, blocker, and next handoff using tracker statuses `Not Started`, `In Progress`, `Completed`.
5. Parallel work is allowed only once shared upstream contracts (`feature_contract.md`, `SPLIT001`, `evaluation_protocol_v1.md`) are frozen. Only one designated editor merges changes to shared registries.
6. **Zero held-out test leakage:** never use the `15%` (`n=153`) held-out test partition to choose cleaning thresholds, engineered features, rare-district cutoffs, hyperparameters, thresholds, or XAI examples. Freeze `G06` first.
7. Keep AI-assisted work strictly `< 25%` of substantive effort (`Untitled document.pdf` Sec. 4) and log every AI usage entry honestly as work proceeds.
8. `S08` (`STEP-048`–`050` / `G09`) is an independent post-course publication track that begins only after `G08` submission and provenance/IRB resolution (`D04`).

## Stage map and calendar framework

| Stage | Steps | Target / Official due (`CSE431` 01–11 Dec 2026) | Exit gate |
|---|---|---|---|
| `S01` Kickoff, industry framing & governance setup | `001`–`004` | `Tue 01 Dec 2026` | `G01` |
| `S02` Dataset provenance, quality audit & EDA | `005`–`011` | `Tue 01 – Wed 02 Dec 2026` | `G02` |
| `S03` Contract, split, cleaning, FE & leakage-safe Pipelines | `012`–`018` | `Wed 02 – Thu 03 Dec 2026` | `G03` |
| `S04` Eight+ baseline models across `>=5` families | `019`–`027` | `Thu 03 – Fri 04 Dec 2026` | `G04` |
| `S05` Hyperparameter tuning, XAI & candidate freeze | `028`–`036` | `Sat 05 – Sun 06 Dec 2026` | `G05`, `G06` |
| `S06` Bilingual industry application & integration | `037`–`042` | `Mon 07 – Tue 08 Dec 2026` | `G07` |
| `S07` Held-out test, 17-sec report, 10-topic slides & release | `043`–`047` | `Wed 09 – Fri 11 Dec 2026` *(Internal buffer Thu 10 Dec)* | `G08` |
| `S08` Post-course publication-readiness study | `048`–`050` | Post-course (supervisor schedule) | `G09` |

## Dependency chain

```text
001–004/G01 → 005–011/G02 → 012–018/G03 → 019–027/G04
→ 028–035/G05 → 036/G06 (candidate & pipeline freeze) → 037–042/G07 (bilingual app ready)
→ 043–044 final untouched held-out test → 045–047/G08 (17-sec report, 10-topic slides, submission)
→ 048–050/G09 (separate post-course journal go/no-go)
```

App UI scaffolding can begin during `S04`–`S05` using stub/schema fixtures, but final performance panels and live inference require the `STEP-036` frozen `.joblib` pipeline, and final held-out metrics cannot populate the UI until `STEP-044`. Parallel model implementation (`STEP-020`–`024`) starts only after `STEP-018` (`G03` PASS) locks the split and `Pipeline` factory.

## Universal session record and artifact contract

Every STEP records: **STEP ID; date/session ID; objective; owner/reviewer; input IDs & SHA-256 hashes; code commit; output paths; decisions (`DEC`/`D`); verification evidence; status (`Not Started` | `In Progress` | `Completed`); blocker; next handoff.** Label assertions as `COURSE REQUIREMENT`, `PLANNING RECOMMENDATION`, `SOURCE FACT`, `OPEN DECISION`, or `EXECUTION EVIDENCE`.

## Gate register summary

| Gate | Minimum evidence to `PASS` | Reassessment trigger |
|---|---|---|
| `G01` Governance & industry scope | 5-member roster/IDs (`D01`), role matrix (`D02`), confirmed schedule/rules (`D03`), 5-point Healthcare framing, repo + `<25%` AI/contribution logs live | Any roster, role, or course-rule change |
| `G02` Data & EDA | `D04` provenance/minor-ethics documented; `DS001` SHA-256 untouched; `utf-8-sig` loader verified; all `1,018×23` defects (`max_temperature_f`, `district`, `fever_days`, `age<18`) audited; `>=4` charts + bounded observations | Raw file, cleaning, or target change |
| `G03` Protocol & Pipelines | `feature_contract.md` & `evaluation_protocol_v1.md` signed; `SPLIT001` disjoint; `DEC` cleaning + CV FE ablation complete; fold-local `ColumnTransformer` + `Pipeline` factory audited leak-free | Split, FE, cleaning, or CV change |
| `G04` Baselines | `>=8` models across `>=5` families (incl. ensemble + MLP) run on identical split/folds/metrics; hand-verified metric script; all logs/warnings/failures recorded | Any estimator, split, or metric change |
| `G05` Tuning & XAI | `>=3` training-only CV searches with before/after tables; global & local XAI aggregated back to original 22 features + survey-bias caveats reviewed | Search grid, candidate, or XAI change |
| `G06` Candidate freeze | Winning pipeline, config, threshold policy, `SPLIT001` hash, and serialized `.joblib` SHA-256 locked BEFORE test exposure | Any post-test parameter/threshold change |
| `G07` App readiness | Bilingual UI loads full `.joblib` by SHA-256; rejects invalid inputs (`'8'`, `'Munshiganj'`); parity `<= 1e-9`; disclaimer visible; clean-clone launch passes | App code, validator, or artifact change |
| `G08` Course submission | Single held-out `EVAL` done; 17-sec PDF report & 10-topic slides (full IDs in every footer) consistent; 5-member + demo rehearsal; `<25%` AI log & contribution signatures; upload receipt | Any report/slide/code revision |
| `G09` Publication go/no-go | Literature gap memo, IRB/minor-age (`14–17`) clearance, external validation strategy, `TRIPOD+AI`/`PROBAST+AI`, venue fit, supervisor/author approvals | Scope, data, or venue change |

---

# S01 — Kickoff, industry framing and governance setup

## STEP-001 — Lock project identity, 5-member roster and Healthcare industry scope (`D01`)

**Objective:** Establish official project title, course details, group number, all five members' full names/IDs, remaining schedule dates, and the 5-point Healthcare industry justification.\
**Why:** `Untitled document.pdf` Sec. 2 warns that accuracy comparisons without clear real-world industry framing fail the project objective, and Sec. 5–6 require all 5 members' full IDs on the cover page and every slide.\
**Owner/reviewer/deadline:** `M1` coordinates / all 5 verify / `OPEN` (Day 1 of kickoff).\
**Prerequisites:** `Untitled document.pdf` read; access to course registration/group roster.\
**Effort/parallel work:** 45–60 minutes; single editor updates `docs/scope.md`.\
**Inputs:** `Untitled document.pdf` Sec. 1–2 & 5–6; team roster; course calendar.\
**Outputs & canonical records:** `docs/scope.md` (`T01` filled); `docs/decisions.md` (`D01` resolved); initial `docs/milestone_evidence.csv` with official dates.\
**Procedure:** (1) Record course code, section, semester, instructor, group number, and exact names/IDs of all 5 members. (2) Confirm or refine the working title (*DengueSense AI...*). (3) Write concise, non-exaggerated answers for all 5 Sec. 2 industry bullets: Healthcare dengue triage problem/significance, intended clinical/community triage stakeholders, proposed ML solution, expected measurable outcomes, and practical bilingual web application. (4) State explicit non-diagnostic boundary (`OS Sec. 1.4`). (5) Populate stage target/official dates (`D03`).\
**Planning prompt:** "Check that every Sec. 2 industry exploration bullet and all 5 member identities are documented without borrowing names or deadlines from reference templates."\
**Implementation prompt:** "Populate `docs/scope.md` from verified team registration and lock the non-diagnostic boundary."\
**Human decisions:** All 5 members approve project title, names/IDs, and industry scope.\
**Version control/evidence:** Commit `docs/scope.md`; save topic-approval receipt if instructor requires early scope upload.\
**Documentation updates:** Tracker, scope brief, decision ledger.\
**Verification:** All 5 full names/IDs exact; all 5 industry bullets addressed; no clinical-diagnosis overclaim.\
**Common mistakes:** Leaving `D01` blank; copying friends' WDBC names/dates; framing app as autonomous diagnostic tool.\
**Recovery:** Reconcile discrepancies with course portal/team chat before `STEP-002`.\
**Definition of Done:** `D01` closed and `docs/scope.md` approved by all 5.\
**Next:** `STEP-002`.

## STEP-002 — Assign the 5-member ownership and peer-review matrix (`D02`)

**Objective:** Give every technical module, baseline model, tuning run, report section, and presentation segment one accountable owner, independent reviewer, and backup.\
**Why:** `Untitled document.pdf` Sec. 6 mandates that every member participate and explain their assigned work, and Sec. 5 requires an honest Individual Team Member Contributions table.\
**Owner/reviewer/deadline:** All 5 members (`M1` records) / `OPEN` (Day 1).\
**Prerequisites:** `STEP-001`.\
**Effort/parallel work:** 45 minutes in one team kickoff meeting.\
**Inputs:** OS Section 11.1 provisional matrix, member coding/writing strengths, availability across remaining weeks.\
**Outputs:** Signed `docs/responsibility_matrix.csv` (`TaskID, deliverable, owner, reviewer, backup, due_date, status`); `D02` closed.\
**Procedure:** (1) Map each of the 5 students (`M1`–`M5`) to substantive technical code + review duties (e.g., `M1` data audit/EDA, `M2` cleaning/encoding/FE/LR-KNN-SVM, `M3` DT/RF/ET/GB-XGB, `M4` metrics/tuning/frozen evaluation/error analysis, `M5` MLP/XAI/bilingual app). (2) Assign separate reviewers for preprocessing/leakage (`M4` checks `M2`), metrics (`M2` checks `M4`), and XAI/app parity (`M2`/`M4` check `M5`). (3) Assign owners for all 17 PDF report sections and 10 slide topics.\
**Planning prompt:** "Audit the role matrix for overloaded owners, unreviewed gates, or missing report/slide coverage."\
**Implementation prompt:** "Write finalized names/IDs into `docs/responsibility_matrix.csv` and record backup owners."\
**Human decisions:** Unanimous 5-member signoff.\
**Version control/evidence:** Commit `docs/responsibility_matrix.csv` and brief meeting summary.\
**Documentation updates:** Decision log `D02`, contribution template.\
**Verification:** Every model, gate, report section (1–17), and slide topic (1–10) has an owner and reviewer; every member owns hands-on technical work.\
**Common mistakes:** Dumping all coding on 1–2 members; leaving `M1` with zero technical ownership; assigning same person as implementer and leakage auditor.\
**Recovery:** Reassign early with dated log entry if a member becomes unavailable.\
**Definition of Done:** `D02` resolved and visible to all 5.\
**Next:** `STEP-003`.

## STEP-003 — Confirm instructor rubric, deadlines and `<25%` AI measurement rule (`D03`, `D11`, `D12`)

**Objective:** Clarify all course-level submission, formatting, demo, and AI-policy rules directly with the instructor/portal.\
**Why:** `Untitled document.pdf` fixes the `<25%` AI limit, 17 report sections, and 10 presentation topics, but leaves exact due dates, submission portal, report template/citation format, hosting requirement, and AI-percentage denominator unstated.\
**Owner/reviewer/deadline:** `M1` with instructor / all verify / `OPEN`.\
**Prerequisites:** `STEP-001`–`002`.\
**Effort/parallel work:** 30 minutes to prepare checklist; update as instructor replies.\
**Inputs:** Course portal announcements, LMS rubric, `Untitled document.pdf` Sec. 4–6.\
**Outputs:** `docs/course_requirements.md`; closed or tracked `D03`, `D11`, `D12`.\
**Procedure:** Confirm: (1) Exact milestone and final submission dates/times; (2) PDF report template/page limit/citation style (IEEE/APA); (3) Whether the working app must be hosted (e.g., Streamlit Community Cloud / Hugging Face) or demonstrated locally; (4) How `<25%` AI assistance is assessed/declared; (5) Whether code/notebook links must accompany the PDF upload.\
**Planning prompt:** "List every ambiguous requirement in `Untitled document.pdf` and assign follow-up deadlines."\
**Implementation prompt:** "Record exact instructor wording and date in `docs/course_requirements.md`; keep unanswered items labeled `OPEN`."\
**Human decisions:** Instructor is authority for rubric interpretation.\
**Version control/evidence:** Store announcement date/locator without exposing private messages.\
**Documentation updates:** `docs/milestone_evidence.csv`, `docs/ai_use.md` format.\
**Verification:** Every open rubric item has a source or follow-up owner.\
**Common mistakes:** Guessing citation style or hosting requirement; estimating AI `<25%` without agreeing how it is tracked.\
**Recovery:** Log AI usage conservatively per artifact while awaiting instructor clarification.\
**Definition of Done:** Course rules logged and scheduled.\
**Next:** `STEP-004`.

## STEP-004 — Initialize repository, environment lock, trackers and Git exclusions (`D14`)

**Objective:** Set up the single source-of-truth workspace, pinned Python environment, shared logs, and strict data/privacy exclusions.\
**Why:** Prevents environment drift, untracked experiments, unverified contribution claims, or accidental pushing of unapproved data.\
**Owner/reviewer/deadline:** `M1` + `M2` / `M5` verifies clone / `OPEN` (`G01`).\
**Prerequisites:** `STEP-001`–`003`.\
**Effort/parallel work:** 1–2 hours; Git setup serialized.\
**Inputs:** OS Sec. 2 layout, `D04`/`D14` initial privacy stance, teammate GitHub usernames.\
**Outputs:** Directory skeleton (`data/`, `notebooks/`, `src/`, `app/`, `models/`, `reports/`, `docs/`), `README.md`, pinned `requirements.txt`, `.gitignore`, `docs/contributions.csv`, `docs/ai_use.md`, `docs/gates.csv`, `G01` assessment.\
**Procedure:** (1) Confirm GitHub remote URL and visibility (`D14`). (2) Create canonical directory tree and `README.md` with setup instructions and non-diagnostic notice. (3) Pin Python & core library versions (`pandas`, `numpy`, `scikit-learn`, `shap`, `lime`, `matplotlib`, `seaborn`, `streamlit`/`gradio`, `joblib`, `pytest`). (4) Configure `.gitignore` excluding virtualenvs, secrets, caches, `reports/publication/`, and `data/` (until `D04` clears raw CSV redistribution). (5) Initialize empty CSV/MD registries (`contributions.csv`, `ai_use.md`, `decisions.md`, `gates.csv`). (6) Have a second teammate clone and verify access. (7) Assess `G01`.\
**Planning prompt:** "Audit `.gitignore` and tracked files so neither raw data with minors nor secrets can be pushed inadvertently."\
**Implementation prompt:** "Create repo structure, pinned environment, and empty registries; verify clean clone by `M5`."\
**Human decisions:** Team confirms Git remote visibility and raw-data exclusion policy.\
**Version control/evidence:** Initial commit hash, `git status` clean, `G01` `PASS` record.\
**Documentation updates:** `docs/repository_map.md`, `README.md`.\
**Verification:** All 5 members have push/pull access; `Dengue_Raw_Research_Data_v1.csv` is NOT staged unless `D04` cleared; `G01` signed.\
**Common mistakes:** Blanket `*.pdf` ignore hiding final report/slides; pushing raw CSV before checking consent/terms; unpinned `requirements.txt`.\
**Recovery:** If sensitive file was staged/committed, unstage immediately or follow Git secret/data-removal recovery before sharing.\
**Definition of Done:** `G01` `PASS` and workspace reproducible.\
**Next:** `STEP-005`.

---

# S02 — Dataset provenance, quality audit and EDA

## STEP-005 — Verify dataset provenance, IRB/consent and usage terms (`D04`)

**Objective:** Document the true origin, collection protocol, clinical label gold standard, ethics/minor-age status, and license of `Dengue_Raw_Research_Data_v1.csv`.\
**Why:** Direct file inspection shows bilingual English/Bengali survey fields, `71.12%` Dhaka concentration, and `23` records aged `14–17` (`RF12`–`RF17`), but no source URL or collection metadata is inside the CSV itself (`Untitled document.pdf` Sec. 3.A requires a clearly documented source).\
**Owner/reviewer/deadline:** `M1` / `M2` & instructor if needed / `OPEN`.\
**Prerequisites:** `G01`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** Original collection form / dataset link / supervisor note / `Dengue_Raw_Research_Data_v1.csv` metadata.\
**Outputs:** `docs/dataset_card.md` (`T03` completed); `D04` decision record.\
**Procedure:** (1) Record exact source (e.g., team-administered survey/hospital intake vs public repository/supervisor-supplied file), dates, and geographic scope. (2) Confirm how `dengue_result` was established (NS1 antigen, IgM/IgG serology, PCR, clinical diagnosis, or self-report). (3) Confirm ethical clearance/consent/de-identification status, explicitly addressing the `23` records with `age < 18` (`14–17`). (4) Record license/redistribution status (can the CSV be committed to GitHub or kept local/restricted?). (5) Document population biases (`75.34%` Male, `71.12%` Dhaka, `82.22%` Urban).\
**Planning prompt:** "Audit every provenance field in `dataset_card.md`; mark unverified facts `OPEN` or `NOT REPORTED` rather than guessing."\
**Implementation prompt:** "Write `docs/dataset_card.md` citing verified source documentation and observed SHA-256 (`2fe2621d...c31`)."\
**Human decisions:** Team & supervisor/instructor confirm dataset legitimacy and redistribution boundary.\
**Version control/evidence:** Commit `docs/dataset_card.md` (metadata only; keep CSV governed per `D04`).\
**Documentation updates:** `README.md` data source section, Risk `R05`.\
**Verification:** Source origin, label definition, minor-age governance, and Git permission explicitly documented.\
**Common mistakes:** Claiming "clinically lab-confirmed" without proof; uploading restricted survey data to a public repo; fabricating a Kaggle/UCI URL.\
**Recovery:** If provenance/consent is incomplete, obtain instructor guidance and keep raw data private.\
**Definition of Done:** `D04` resolved and `docs/dataset_card.md` complete.\
**Next:** `STEP-006`.

## STEP-006 — Preserve immutable raw data and build UTF-8-BOM intake script

**Objective:** Protect `Dengue_Raw_Research_Data_v1.csv` (`DS001`) read-only and create a deterministic loader that handles UTF-8 BOM (`\xef\xbb\xbf`) safely.\
**Why:** Byte inspection proved the CSV starts with a UTF-8 BOM (`b'\xef\xbb\xbfa'`). Reading without `utf-8-sig` corrupts the first header into `\ufeffage`, breaking downstream code.\
**Owner/reviewer/deadline:** `M2` / `M1` / `OPEN`.\
**Prerequisites:** `STEP-005`.\
**Effort/parallel work:** 1 hour.\
**Inputs:** `Dengue_Raw_Research_Data_v1.csv`, SHA-256 `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`.\
**Outputs:** Read-only `data/raw/Dengue_Raw_Research_Data_v1.csv`, `src/data/load_dengue.py`, unit test confirming hash + 23 exact headers.\
**Procedure:** (1) Place original CSV untouched under `data/raw/` (verify SHA-256 unchanged). (2) Implement `load_raw_dengue(path, verify_hash=True)` opening with `encoding='utf-8-sig'` and `keep_default_na=True`. (3) Assert exact 23 column names in expected order and `shape == (1018, 23)` on `DS001`. (4) Fail loudly on schema or hash mismatch.\
**Planning prompt:** "Ensure no function in `src/data/` ever writes back to `data/raw/` or silently renames unexpected columns."\
**Implementation prompt:** "Implement `src/data/load_dengue.py` with SHA-256 check, `utf-8-sig` parsing, and strict schema assertions."\
**Human decisions:** `M2` & `M1` sign canonical raw path.\
**Version control/evidence:** Commit `src/data/load_dengue.py` + test output.\
**Documentation updates:** `docs/dataset_card.md`, `README.md`.\
**Verification:** `python -m src.data.load_dengue` passes; `age` parses cleanly without `\ufeff`; raw SHA-256 identical.\
**Common mistakes:** Saving Excel-reformatted CSV over `Dengue_Raw_Research_Data_v1.csv`; hardcoding local Windows paths like `C:\Users\...`.\
**Recovery:** Restore original bytes matching SHA-256 `2fe2621d...c31`.\
**Definition of Done:** Deterministic read-only loader passes hash & schema assertions.\
**Next:** `STEP-007`.

## STEP-007 — Reconcile schema, bilingual categories and target counts

**Objective:** Programmatically verify every column name, data type, categorical vocabulary, and target balance before quality repair.\
**Why:** Mix of integers, bilingual English/Bengali strings, dirty temperature strings, and absent ID columns must be explicitly verified in code.\
**Owner/reviewer/deadline:** `M1` / `M2` / `OPEN`.\
**Prerequisites:** `STEP-006`.\
**Effort/parallel work:** 45–60 minutes.\
**Inputs:** `load_raw_dengue()` output.\
**Outputs:** `reports/tables/TAB01_schema_summary.csv` and programmatic assertions.\
**Procedure:** (1) Assert `dengue_result` has exactly two values (`Dengue Positive (ডেঙ্গু পজিটিভ)` = `630`, `Dengue Negative (ডেঙ্গু নেগেটিভ)` = `388`). (2) Verify zero ID column exists and document row-index tracking. (3) Tabulate exact unique string sets for all 14 bilingual categorical columns. (4) Separate numeric/ordinal columns (`8`) from binary (`10`), 3-level (`3`), and geographic (`1`) predictors.\
**Planning prompt:** "Verify that all 22 predictors and 1 target column match the dataset card counts exactly."\
**Implementation prompt:** "Write schema reconciliation script emitting `TAB01_schema_summary.csv`."\
**Human decisions:** Confirm `Dengue Positive` as positive class `1`.\
**Version control/evidence:** Commit script and generated `TAB01_schema_summary.csv`.\
**Documentation updates:** `docs/dataset_card.md`.\
**Verification:** Counts tie 100% (`1,018` rows, `630/388` target, `22` predictors).\
**Common mistakes:** Counting `23` as `23` predictors; forgetting `max_temperature_f` parsed as `str`/`object`.\
**Recovery:** Fix discrepancy and rerun audit script.\
**Definition of Done:** Auditable schema table generated from code.\
**Next:** `STEP-008`.

## STEP-008 — Deep audit of missingness, anomalies, whitespace, duplicates and minor ages

**Objective:** Quantify every data-quality defect in `Dengue_Raw_Research_Data_v1.csv` without modifying raw data.\
**Why:** Standard `.isna().sum()` misses `'Munshiganj'` and `'8'` in `max_temperature_f`, misses `296` trailing-space `district` strings, and ignores biological edge values (`fever_days == 0`).\
**Owner/reviewer/deadline:** `M1` / `M2` & `M4` / `OPEN`.\
**Prerequisites:** `STEP-007`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** Loaded raw DataFrame.\
**Outputs:** `reports/data_quality_v1.md` (`T04` filled) and `reports/tables/TAB02_quality_audit.csv`.\
**Procedure:** (1) Audit `max_temperature_f`: verify `12` `NaN`s, `1` text `'Munshiganj'` (row `467`), `1` implausible numeric `'8'` (row `264`), and target distribution of those `14` rows (`10` Negative / `4` Positive). (2) Audit `district`: quantify `296` whitespace-padded strings (`28` raw -> `20` stripped -> `19` stripped+title -> `18` spelling-canonicalized), `Dhaka` = `724`, and list `10` sparse districts (`<=4` rows). (3) Audit `fever_days` (`2` zeros at rows `73`, `311`; `7` rows `>=15`). (4) Verify `0` exact duplicate rows and `0` duplicate 22-feature vectors (raw and stripped). (5) Document `23` rows with `age < 18` (`14–17`). (6) Inspect `0–10` symptom scales (`headache_severity`, `retro_orbital_pain`, `muscle_pain`, `joint_pain`, `vomiting_per_day`) for missing levels or outliers.\
**Planning prompt:** "Ensure no non-null sentinel string or whitespace anomaly goes unreported."\
**Implementation prompt:** "Generate `reports/data_quality_v1.md` from automated audit checks without dropping or altering raw rows."\
**Human decisions:** `M1`/`M2` flag items requiring `DEC` cleaning rules in `STEP-015`.\
**Version control/evidence:** Commit audit script & `reports/data_quality_v1.md`.\
**Documentation updates:** Risk register (`R02`, `R03`, `R05`).\
**Verification:** Every single defect count ties directly to `DS001`.\
**Common mistakes:** Saying "only 12 missing values exist" (ignoring `'Munshiganj'` and `'8'`); failing to check `district` whitespace.\
**Recovery:** Re-run full type/range/whitespace audit if a new defect emerges.\
**Definition of Done:** Complete defect inventory documented and reviewed.\
**Next:** `STEP-009`.

## STEP-009 — Execute reproducible EDA notebook with `>=4` visualization families

**Objective:** Produce clean, reproducible EDA charts covering distributions, missingness/anomalies, correlations, class splits, and geographic/symptom patterns (`Untitled document.pdf` Sec. 3.A).\
**Why:** Course grading requires thorough EDA across features, target, missingness, outliers, and correlations using appropriate visualizations.\
**Owner/reviewer/deadline:** `M1` / `M2` & `M4` / `OPEN`.\
**Prerequisites:** `STEP-007`–`008`.\
**Effort/parallel work:** 2–4 hours.\
**Inputs:** Unmodified `load_raw_dengue()` + read-only visualization normalization (e.g., temporary numeric parsing of `max_temperature_f` & stripped `district` clearly annotated in chart captions).\
**Outputs:** Executed `notebooks/01_eda_audit.ipynb` + saved high-DPI figures in `reports/figures/`:
  - `FIG01_target_and_demographics.png` (target class balance `630/388`, gender `767/251`, urban/rural `area_type`, top districts vs Long-Tail `71.12%` Dhaka skew);
  - `FIG02_numeric_distributions_and_outliers.png` (histograms/KDEs + boxplots split by `dengue_result` for `age`, `fever_days`, cleaned `max_temperature_f`, pain scores, `vomiting_per_day`);
  - `FIG03_missingness_and_data_defects.png` (visual breakdown of `max_temperature_f` defects & `district` whitespace inflation `28 -> 18`);
  - `FIG04_correlation_and_association_heatmaps.png` (Spearman/Pearson numeric correlation heatmap + Cramér's V / positivity-rate comparison across all 13 binary/3-level symptoms & exposures);
  - `FIG05_symptom_positivity_rates.png` (stacked/grouped positivity bars highlighting `early_fatigue`, `early_appetite_loss`, `early_nausea`, `early_bleeding`, `early_abdominal_pain`, `early_diarrhea`).\
**Procedure:** Run notebook cleanly top-to-bottom on a restarted kernel; include exact `N`, units, and captions on every figure; never touch test-split logic inside EDA.\
**Planning prompt:** "Verify every plot uses readable labels, counts, and honest titles without implying clinical causation."\
**Implementation prompt:** "Execute `01_eda_audit.ipynb` cleanly and export `FIG01`–`FIG05` at 300 DPI."\
**Human decisions:** `M1` & `M4` approve figure clarity.\
**Version control/evidence:** Commit notebook + `FIG01`–`FIG05`.\
**Documentation updates:** Tracker, Report Sec. 7 asset list.\
**Verification:** All 5 figures render cleanly, no overlapping text, numbers match `TAB01`–`TAB02`.\
**Common mistakes:** Cluttered raw 28-district bar charts; omitting `NaN`/`'8'` explanations in temperature plots; inventing lab metrics.\
**Recovery:** Restart kernel, fix labeling/aggregation, regenerate.\
**Definition of Done:** Reproducible EDA notebook and `>=4` figure families complete.\
**Next:** `STEP-010`.

## STEP-010 — Write bounded EDA observations and dataset bias disclosures

**Objective:** Synthesize `4–6` evidence-backed EDA observations and explicit dataset limitations.\
**Why:** `Dengue_Raw_Research_Data_v1.csv` contains unusual patterns (e.g., `early_abdominal_pain` & `early_diarrhea` having lower raw dengue positivity rates than `No`; `early_fatigue` `No` having `0.87%` positivity; `71.12%` Dhaka skew) that require honest scientific interpretation.\
**Owner/reviewer/deadline:** `M1` / `M4` & `M2` / `OPEN`.\
**Prerequisites:** `STEP-009`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** `TAB01`–`TAB02`, `FIG01`–`FIG05`, `docs/dataset_card.md`.\
**Outputs:** `reports/eda_observations.md` (draft text ready for Report Sec. 6–7 & 14).\
**Procedure:** Write numbered observations tied to exact figures/tables covering: (1) Moderate class imbalance (`61.89%` Positive vs `38.11%` Negative) & male/urban skew (`75.34%` Male, `82.22%` Urban, `71.12%` Dhaka); (2) Numeric symptom shifts (higher mean `headache_severity` `9.41 vs 7.04`, `muscle_pain` `8.30 vs 6.03`, `max_temp` `103.78 vs 101.50 °F`, `vomiting_per_day` `2.56 vs 1.04` in positives); (3) Extreme separation in `early_fatigue` (`79.80% vs 0.87%`) & `early_appetite_loss` (`84.35% vs 1.81%`) and inverse raw rates in `early_abdominal_pain`/`early_diarrhea` — flagged as possible survey recall/recruitment structure requiring XAI scrutiny; (4) Data defects (`14` temperature anomalies predominantly among negatives, `296` whitespace `district` entries); (5) Absence of lab/clinical severity markers (platelets/NS1).\
**Planning prompt:** "Audit every observation sentence against `TAB01`/`FIG01–05` and strip causal or diagnostic claims."\
**Implementation prompt:** "Draft `reports/eda_observations.md` citing exact counts and figure IDs."\
**Human decisions:** `M1` writes; `M2` & `M4` fact-check.\
**Version control/evidence:** Commit `reports/eda_observations.md`.\
**Documentation updates:** Report Sec. 6, 7, 14 drafts.\
**Verification:** Zero unsupported numbers; survey bias and geographic skew honestly stated.\
**Common mistakes:** Claiming "abdominal pain protects against dengue"; claiming nationwide applicability.\
**Recovery:** Rewrite overstated claims with bounded descriptive wording.\
**Definition of Done:** Reviewed EDA prose ready for `G02`.\
**Next:** `STEP-011`.

## STEP-011 — Assess `G02` and close Dataset & EDA stage

**Objective:** Verify all dataset provenance, audit, and EDA evidence before defining splits or preprocessing.\
**Owner/reviewer/deadline:** `M1` presents / `M2` & `M4` assess / `OPEN` (`G02`).\
**Prerequisites:** `STEP-005`–`010`.\
**Effort/parallel work:** 30–45 minutes.\
**Inputs:** `dataset_card.md`, `load_dengue.py`, `data_quality_v1.md`, `01_eda_audit.ipynb`, `FIG01`–`05`, `eda_observations.md`.\
**Outputs:** `G02` assessment row in `docs/gates.csv` (`PASS`/`OPEN`/`FAIL`).\
**Procedure:** Verify `DS001` hash unchanged, `D04` provenance/ethics resolved (or explicit restriction maintained), all 5 quality checks & `>=4` chart types verified, and milestone tracker updated.\
**Planning prompt:** "Inspect `G02` criteria item-by-item against actual files on disk."\
**Implementation prompt:** "Record `G02` outcome and exact `DS001`/commit hashes in `docs/gates.csv`."\
**Human decisions:** `M2` & `M4` co-sign `G02`.\
**Version control/evidence:** Commit `docs/gates.csv` and `docs/milestone_evidence.csv`.\
**Documentation updates:** Tracker, Risk log.\
**Verification:** Downstream modeling stays blocked unless `G02` is `PASS`.\
**Common mistakes:** Passing `G02` while `D04` minor-ethics/source status is ignored.\
**Recovery:** Keep `G02` `OPEN` with concrete recovery owner if provenance check awaits reply.\
**Definition of Done:** `G02` `PASS` recorded.\
**Next:** `STEP-012`.

---

# S03 — Contract, split, cleaning, feature engineering and leakage-safe Pipelines

## STEP-012 — Lock bilingual target and 22-feature schema contract

**Objective:** Formalize exact target encoding, canonical bilingual normalization maps, and predictor types/order.\
**Why:** Bilingual English/Bengali strings (`'Yes (হ্যাঁ)'`, `'No (না)'`, `'Not sure (নিশ্চিত নই)'`) and missing ID column require one shared contract across training, XAI, and the live app.\
**Owner/reviewer/deadline:** `M2` / `M1` & `M4` / `OPEN`.\
**Prerequisites:** `G02` `PASS`.\
**Effort/parallel work:** 1 hour.\
**Inputs:** `TAB01_schema_summary.csv`, `data_quality_v1.md`.\
**Outputs:** `docs/feature_contract.md` + `src/preprocessing/schema.py` (constants, exact 22 predictor list, bilingual value maps, target mapping `1 = Dengue Positive`, `0 = Dengue Negative`).\
**Procedure:** Define exact expected string tokens for all 14 categorical columns, biological range specs for numeric features, canonical `district` cleanup dictionary, and deterministic `ROW_0000`–`ROW_1017` identifier policy (excluded from predictors!).\
**Planning prompt:** "Ensure every categorical mapping handles both raw CSV bilingual strings and UI form inputs identically."\
**Implementation prompt:** "Create `docs/feature_contract.md` and `src/preprocessing/schema.py` with schema validation tests."\
**Human decisions:** All 5 approve positive class `1 = Dengue Positive`.\
**Version control/evidence:** Commit `feature_contract.md` + hash.\
**Documentation updates:** `README.md`, App specification.\
**Verification:** Schema validator passes on all `1,018` rows of `DS001` and catches synthetic corruptions.\
**Common mistakes:** Mixing up `'Yes'`/`'No'` mappings; letting `ROW_ID` leak into `X`.\
**Recovery:** Bump contract version and invalidate downstream runs if schema changes.\
**Definition of Done:** Frozen, tested bilingual feature contract.\
**Next:** `STEP-013`.

## STEP-013 — Preregister split, CV, metric and threshold protocol (`D05`, `D10`)

**Objective:** Lock holdout ratio, CV folds, random seed, evaluation metrics, calibration plan, and threshold rule before seeing any score.\
**Why:** Choosing seeds, folds, or thresholds after viewing test results invalidates held-out evaluation.\
**Owner/reviewer/deadline:** `M2` & `M4` draft / all 5 approve / `OPEN`.\
**Prerequisites:** `STEP-012`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** Class counts (`630/388`), `Untitled document.pdf` Sec. 3.C–E.\
**Outputs:** `docs/evaluation_protocol_v1.md` (`T05`), closing `D05` & initiating `D10`.\
**Procedure:** (1) Fix stratified three-way split (`70 / 15 / 15` -> `712` train / `153` validation / `153` test, `random_state=42`). (2) Fix training-only `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` on `train` (`n=712`) for CV baselines/tuning, plus `validation` (`n=153`) as dedicated validation holdout for candidate comparison, calibration, and threshold locking. (3) Lock required metrics: Accuracy, Positive Precision, Positive Recall (Sensitivity), Specificity, Positive F1, Macro F1, ROC-AUC, PR-AUC, Brier Score. (4) Lock threshold policy (`D10`): evaluate fixed `0.50` alongside `validation`-selected screening threshold cleanly without touching `test`. (5) Define tie-breaking and candidate selection criteria.\
**Planning prompt:** "Audit protocol for any unstated averaging rule, threshold ambiguity, or test-access leak."\
**Implementation prompt:** "Write `docs/evaluation_protocol_v1.md` and lock config parameters in `src/configs/protocol.yaml`."\
**Human decisions:** All 5 members sign protocol before modeling.\
**Version control/evidence:** Git commit precedes all `SPLIT` and `RUN` files.\
**Documentation updates:** Decision log `D05`, `D10`.\
**Verification:** Every metric formula, positive class, split ratio, CV fold count, and seed is explicit.\
**Common mistakes:** Comparing models across different CV folds; picking split seed by trial-and-error.\
**Recovery:** Issue `evaluation_protocol_v2.md` before `G06` and re-run affected baselines if changed.\
**Definition of Done:** Signed protocol committed before split generation.\
**Next:** `STEP-014`.

## STEP-014 — Create and verify the locked `70/15/15` stratified train/val/test split (`SPLIT001`)

**Objective:** Partition `1,018` rows once into immutable `train` (`712`), `val` (`153`), and `test` (`153`) manifests.\
**Why:** Guarantees all `8+` models, feature-engineering ablations, and tuning runs see identical `train`/`val` rows while keeping `test` untouched.\
**Owner/reviewer/deadline:** `M2` builds / `M4` audits / `OPEN`.\
**Prerequisites:** `STEP-012`–`013`.\
**Effort/parallel work:** 45 minutes; single-owner execution.\
**Inputs:** `DS001`, `protocol.yaml`.\
**Outputs:** `src/data/make_split.py`, `reports/splits/SPLIT001.csv` (RowIndex, row_sha256, `dengue_result`, partition), split summary table.\
**Procedure:** Run two-stage stratified split once on raw row indices using `random_state=42`; assert `len(train) == 712`, `len(val) == 153`, `len(test) == 153`, pairwise disjointness across all three splits, and matching class ratio (~`61.9%` positive in all three); restrict `test` evaluation access until `G06`.\
**Planning prompt:** "Verify zero row overlap and exact class stratification in `SPLIT001`."\
**Implementation prompt:** "Generate `SPLIT001.csv` deterministically from `DS001` and save split SHA-256."\
**Human decisions:** `M2` & `M4` sign split parity.\
**Version control/evidence:** Commit `make_split.py` (and `SPLIT001.csv` metadata/hash per `D04`/`D14`).\
**Documentation updates:** `docs/dataset_card.md`, `evaluation_protocol_v1.md`.\
**Verification:** Disjointness & count assertions pass deterministically across machines.\
**Common mistakes:** Splitting inside individual notebooks; applying `SMOTE` or cleaning drop before creating `SPLIT001`.\
**Recovery:** Regenerate only prior to modeling under a new `SPLIT002` ID.\
**Definition of Done:** Reproducible, audited `SPLIT001` locked.\
**Next:** `STEP-015`.

## STEP-015 — Finalize cleaning rules (`DEC`) and class-balance policy (`D06`)

**Objective:** Turn every `STEP-008` quality defect into explicit, testable code decisions.\
**Why:** Dropping `14` bad-temperature rows shifts class ratio (`10/14` are Negative!), and mishandling `district` typos or rare towns breaks inference.\
**Owner/reviewer/deadline:** `M2` & `M1` propose / `M4` reviews / `OPEN`.\
**Prerequisites:** `STEP-008`, `STEP-014`.\
**Effort/parallel work:** 1 hour.\
**Inputs:** `data_quality_v1.md`, training split summary.\
**Outputs:** `DEC001`–`DEC005` in `docs/decisions.md`, stateless cleaning module `src/preprocessing/cleaners.py`, sensitivity comparison plan.\
**Procedure:** Formalize:
- `DEC001` (`max_temperature_f`): Strip strings, parse numeric with `errors='coerce'` (`'Munshiganj'` -> `NaN`), enforce clinical validity bounds `[95.0, 108.0]` °F (`'8'` -> `NaN`), and retain all rows; impute the `14` resulting `NaN`s **inside training folds** using median + binary `temp_missing_flag`.
- `DEC002` (`district`): Strip whitespace, apply title case, map verified typos (`'Munsiganj'` -> `'Munshiganj'`, confirm `'Chadpur'` -> `'Chandpur'` & `'Kishorganj'` -> `'Kishoreganj'`); handle rare districts via fold-local `OneHotEncoder(min_frequency=...)` (e.g., `min_frequency=5` or `10`, evaluated in CV).
- `DEC003` (`fever_days`): Retain `0` (`n=2`) and `15–16` (`n=7`) rows; test sensitivity in CV (`with` vs `without` `fever_days==0` and `bad_temp` rows).
- `DEC004` (`Not sure` levels): Preserve `'Not sure (নিশ্চিত নই)'` in `household_dengue_exposure_14d` (`n=7`) and `stagnant_water` (`n=98`) as explicit category rather than imputing away uncertainty!
- `DEC005` (Class balance `61.89% / 38.11%`): Natural mild imbalance (~1.62:1); compare baseline un-weighted vs `class_weight='balanced'` (or fold-local `SMOTE` if explored) inside training CV only; **never** rebalance test data.\
**Planning prompt:** "Audit each `DEC` rule to confirm zero dataset-wide learned statistics cross train/test boundaries."\
**Implementation prompt:** "Implement `src/preprocessing/cleaners.py` and unit tests verifying `row 264 ('8')` and `row 467 ('Munshiganj')` coerce cleanly to `NaN`."\
**Human decisions:** `M1`/`M2` propose; `M4` checks impact on Sensitivity/Specificity.\
**Version control/evidence:** Commit cleaners + unit tests.\
**Documentation updates:** `docs/decisions.md` (`D06`), `feature_contract.md`.\
**Verification:** Unit tests pass on every edge case; zero silent row drops.\
**Common mistakes:** Dropping rows in `cleaners.py` after `SPLIT001`; using `df['max_temperature_f'].median()` globally before CV.\
**Recovery:** Revert global operation, keep `DEC` history, bump version.\
**Definition of Done:** All `D06` cleaning & imbalance rules coded and tested.\
**Next:** `STEP-016`.

## STEP-016 — Design and CV-ablate domain Feature Engineering (`D07`, `Untitled document.pdf` Sec. 3.B)

**Objective:** Implement clinically grounded row-wise engineered features and verify via training-only CV whether they improve model performance.\
**Why:** Feature engineering is explicitly required (`Untitled document.pdf` Sec. 3.B), yet redundant collinear features can sometimes hurt linear/distance models—CV ablation gives objective evidence.\
**Owner/reviewer/deadline:** `M2` / `M4` & `M1` / `OPEN`.\
**Prerequisites:** `STEP-015`.\
**Effort/parallel work:** 2 hours.\
**Inputs:** `train` partition of `SPLIT001`, `cleaners.py`.\
**Outputs:** Stateless `DengueFeatureEngineer(BaseEstimator, TransformerMixin)` in `src/preprocessing/features.py`, `notebooks/02_feature_engineering_ablation.ipynb`, CV comparison table (`Set A: 22 base features` vs `Set B: base + engineered features`).\
**Procedure:** (1) Implement deterministic, row-wise (zero-leakage) engineered features inside sklearn `TransformerMixin`:
  - `pain_severity_mean`: mean of `headache_severity`, `retro_orbital_pain`, `muscle_pain`, `joint_pain`;
  - `early_symptom_count`: sum across all 8 binary `early_*` indicators (`0`–`8`);
  - `warning_sign_flag`: binary indicator (`early_bleeding == 1` OR `early_abdominal_pain == 1` OR `vomiting_per_day >= 3`);
  - `high_fever_flag`: `1` if imputed `max_temperature_f >= 103.0` °F else `0` (plus `temp_missing_flag` tracking coerced/missing temp);
  - `exposure_risk_score`: `household_dengue_exposure_14d == Yes` (`1`) + `stagnant_water == Yes` (`1`) (`0`–`2`).
(2) Implement `get_feature_names_out()` cleanly so XAI tracks engineered features transparently. (3) Run fast 5-fold/10-fold training CV ablation across representative models (e.g., Logistic Regression & Random Forest) comparing `Set A` vs `Set B`. (4) Record `D07` decision adopting `Set B` (or keeping only helpful subset) based strictly on training CV.\
**Planning prompt:** "Confirm every engineered feature uses only intra-row values or post-imputer values inside the pipeline."\
**Implementation prompt:** "Implement `DengueFeatureEngineer` with sklearn `check_estimator` compatibility and run `02_feature_engineering_ablation.ipynb`."\
**Human decisions:** `M2` & `M4` approve `D07` feature set before baseline freeze.\
**Version control/evidence:** Commit `features.py` + `TAB03_fe_ablation.csv`.\
**Documentation updates:** `docs/feature_contract.md`, Report Sec. 8 draft.\
**Verification:** Zero leakage; `get_feature_names_out()` matches column dimension; `D07` recorded.\
**Common mistakes:** Computing z-scores across whole dataset inside feature engineer; ignoring collinearity in Logistic Regression/SHAP.\
**Recovery:** Drop collinear/harmful engineered features via `D07` update before `S04`.\
**Definition of Done:** Validated feature engineering module & ablation table.\
**Next:** `STEP-017`.

## STEP-017 — Build model-specific leakage-safe `ColumnTransformer` & `Pipeline` factory

**Objective:** Construct one shared factory returning estimator-appropriate preprocessing pipelines fit strictly inside training folds.\
**Why:** Scale-sensitive models (`LR`, `KNN`, `SVM`, `MLP`) fail or misbehave without scaling, whereas trees (`DT`, `RF`, `ET`, `GB`) work cleanly on unscaled numeric features—yet all models still require fold-local numeric imputation and categorical encoding.\
**Owner/reviewer/deadline:** `M2` / `M4` & `M3` / `OPEN`.\
**Prerequisites:** `STEP-015`–`016`.\
**Effort/parallel work:** 2–3 hours.\
**Inputs:** `cleaners.py`, `features.py`, `D06` & `D07` decisions.\
**Outputs:** `src/preprocessing/pipelines.py` (`build_preprocessor(scale_numeric: bool)` and `build_full_pipeline(estimator, scale_numeric: bool)`), unit tests.\
**Procedure:** (1) Chain stateless `DengueCleaner` -> `SimpleImputer` -> `DengueFeatureEngineer` -> `ColumnTransformer` (`numeric`: optional `StandardScaler`; `binary`: passthrough `0/1`; `3-level`: `OneHotEncoder(handle_unknown='ignore')`; `district`: `OneHotEncoder(min_frequency=..., handle_unknown='infrequent_if_exist')`). (2) Optionally wrap inside `imblearn.pipeline.Pipeline` ONLY if fold-local resampling is selected in `D06`. (3) Verify `.get_feature_names_out()` returns human-readable names for every transformed column (`num__age`, `cat__district_Dhaka`, etc.).\
**Planning prompt:** "Trace fit/transform calls across a 2-fold CV split to prove test/val fold medians and OHE categories never enter training stats."\
**Implementation prompt:** "Implement `src/preprocessing/pipelines.py` exposing `estimator__*` hyperparameters cleanly for `GridSearchCV`."\
**Human decisions:** `M2` builds; `M4` checks compatibility with search wrapper.\
**Version control/evidence:** Commit `pipelines.py` + pytest verification.\
**Documentation updates:** Architecture diagram for Report Sec. 5 & 8.\
**Verification:** Both scaled and unscaled pipelines fit/predict on raw DataFrame inputs; zero `NaN`s remain post-transform.\
**Common mistakes:** Fitting `ColumnTransformer` before `cross_validate`; losing feature names by converting to unnamed NumPy arrays prematurely.\
**Recovery:** Fix `Pipeline` structure and rerun `G03` check.\
**Definition of Done:** Reusable pipeline factory ready for all `8+` estimators.\
**Next:** `STEP-018`.

## STEP-018 — Conduct independent leakage audit and pass `G03`

**Objective:** Independently verify split disjointness, pipeline fold boundaries, and contract parity before training all baselines.\
**Owner/reviewer/deadline:** `M2` submits / `M4` audits / `OPEN` (`G03`).\
**Prerequisites:** `STEP-012`–`017`.\
**Effort/parallel work:** 45–60 minutes; auditor != builder.\
**Inputs:** `SPLIT001`, `feature_contract.md`, `evaluation_protocol_v1.md`, `src/preprocessing/`.\
**Outputs:** `reports/leakage_audit_G03.md`, `G03` `PASS` in `docs/gates.csv`.\
**Procedure:** Run `M4` audit against all 5 OS Sec. 5.5 checks + synthetic leakage unit test (verify scaler mean/imputer median differ across CV folds and exclude test rows completely).\
**Planning prompt:** "Try to break the pipeline with unseen districts (`'Sylhet'`), `'Munshiganj'` text in temperature, and missing values."\
**Implementation prompt:** "Run automated leakage/edge-case test suite and log `G03` assessment."\
**Human decisions:** `M4` signs `G03`.\
**Version control/evidence:** Commit audit + test logs.\
**Documentation updates:** `docs/gates.csv`, milestone tracker.\
**Verification:** Zero unresolved leakage paths; `G03` `PASS`.\
**Common mistakes:** Rubber-stamping without running adversarial unseen-district / bad-temp test.\
**Recovery:** Fix leak, bump protocol/pipeline revision, re-audit.\
**Definition of Done:** `G03` `PASS` unlocks parallel `S04` modeling.\
**Next:** `STEP-019`.

---

# S04 — Eight+ baseline models across `>=5` families and comparable metrics

## STEP-019 — Define shared model catalog and common run harness

**Objective:** Build one unified runner so all `8+` estimators execute on the exact same `SPLIT001` training partition, CV folds, and metric schema.\
**Why:** Prevents separate notebooks from accidentally using inconsistent folds, metrics, or class polarity.\
**Owner/reviewer/deadline:** `M4` designs / `M2` checks pipeline integration / `OPEN`.\
**Prerequisites:** `G03` `PASS`.\
**Effort/parallel work:** 1–2 hours; precedes parallel model coding.\
**Inputs:** `evaluation_protocol_v1.md`, `pipelines.py`.\
**Outputs:** `src/models/catalog.py`, `src/models/run_baseline.py`, `src/configs/MODEL*.yaml`, initial `models/registry/model_registry.csv`.\
**Procedure:** Register at least **8 distinct models** spanning **6 families** (`Logistic Regression`, `KNN`, `SVM`, `Decision Tree`, `Random Forest`, `Extra Trees`, `Gradient Boosting` [or `XGBoost`/`LightGBM` per `D08`], `MLP Classifier`), specify `scale_numeric=True/False`, explicit baseline params (no implicit defaults left undocumented), continuous score method (`predict_proba[:, 1]` vs `decision_function`), and standard JSON/CSV output logger emitting `RUN####` artifacts.\
**Planning prompt:** "Verify `Untitled document.pdf` Sec. 3.C counts: `>=8` models, `>=5` families, `>=1` ensemble, `>=1` neural network."\
**Implementation prompt:** "Implement `catalog.py` and `run_baseline.py` logging CV fold scores, runtime, warnings, and commit hash."\
**Human decisions:** All model owners agree explicit baseline configs (`D08`).\
**Version control/evidence:** Commit harness and config YAMLs.\
**Documentation updates:** Model catalog in Report Sec. 9.\
**Verification:** Dry-run executes cleanly and logs identical CV fold indices.\
**Common mistakes:** Allowing `SVM(probability=False)` without mapping `decision_function` for ROC-AUC; leaving `random_state=None`.\
**Recovery:** Standardize wrapper before recording official baselines.\
**Definition of Done:** Unified model harness verified.\
**Next:** `STEP-020`.

## STEP-020 — Implement Logistic Regression baseline (Linear / Statistical family)

**Objective:** Establish interpretable linear baseline on scaled numeric + encoded categorical predictors.\
**Owner/reviewer/deadline:** `M2` / `M4` / `OPEN`.\
**Prerequisites:** `STEP-019`.\
**Effort/parallel work:** 1 hour (parallel with `STEP-021`–`024`).\
**Inputs:** `MODEL-LR-BASE.yaml`, scaled pipeline branch.\
**Outputs:** `RUN001` baseline CV metrics, coefficients inspection note, convergence log.\
**Procedure:** Explicit `solver='lbfgs'`, `C=1.0`, `max_iter=1000`, `class_weight=None` (and optionally record balanced sensitivity variant under separate `RUN` ID), `random_state=42`; log convergence status and `predict_proba` column `[0, 1]` order.\
**Planning prompt:** "Check whether `max_iter=1000` converges cleanly after OHE rare-district grouping."\
**Implementation prompt:** "Run `MODEL-LR-BASE` through `run_baseline.py` and save `RUN001`."\
**Human decisions:** Confirm baseline `C` and solver.\
**Version control/evidence:** Commit `MODEL-LR-BASE.yaml` and `RUN001`.\
**Documentation updates:** `model_registry.csv`.\
**Verification:** Zero `ConvergenceWarning`; positive class `1` probability verified.\
**Common mistakes:** `max_iter=100` failing to converge silently; misreading log-odds on scaled vs OHE features.\
**Recovery:** Document convergence issue, increase `max_iter` under new `RUN` ID.\
**Definition of Done:** Traceable LR baseline complete.\
**Next:** `STEP-021`.

## STEP-021 — Implement KNN and SVM baselines (Distance & Kernel families)

**Objective:** Implement distance-based (`KNeighborsClassifier`) and kernel-based (`SVC`) baselines using the scaled pipeline branch.\
**Owner/reviewer/deadline:** `M2` / `M4` / `OPEN`.\
**Prerequisites:** `STEP-019`.\
**Effort/parallel work:** 1–2 hours (parallel).\
**Inputs:** `MODEL-KNN-BASE.yaml`, `MODEL-SVM-BASE.yaml`, scaled pipeline.\
**Outputs:** `RUN002` (KNN) and `RUN003` (SVM) CV logs & metrics.\
**Procedure:** Explicitly define KNN (`n_neighbors=5`, `weights='uniform'`, `metric='minkowski'`, `p=2`) and SVM (`kernel='rbf'`, `C=1.0`, `gamma='scale'`, `probability=True` with `random_state=42` — noting Platt scaling inside CV vs `decision_function`). Verify scaling runs fold-locally.\
**Planning prompt:** "Verify SVM `probability=True` uses internal CV safely and agrees in sign with `decision_function`."\
**Implementation prompt:** "Execute `MODEL-KNN-BASE` and `MODEL-SVM-BASE` via common harness."\
**Human decisions:** Approve explicit baseline settings.\
**Version control/evidence:** Commit configs and `RUN002`–`003`.\
**Documentation updates:** `model_registry.csv`.\
**Verification:** Same CV folds as `RUN001`; continuous scores saved for ROC/PR-AUC.\
**Common mistakes:** Running KNN/SVM unscaled (letting `age` `14–71` and `max_temperature_f` `99–107` dominate `0–10` pain scores and `0/1` symptoms!).\
**Recovery:** Verify `scale_numeric=True`, rerun under new `RUN` ID.\
**Definition of Done:** Distance and kernel baselines logged.\
**Next:** `STEP-022`.

## STEP-022 — Implement Decision Tree and Random Forest baselines (Single Tree & Bagging Ensemble)

**Objective:** Implement single interpretable tree (`DecisionTreeClassifier`) and bagging ensemble (`RandomForestClassifier`).\
**Owner/reviewer/deadline:** `M3` / `M4` / `OPEN`.\
**Prerequisites:** `STEP-019`.\
**Effort/parallel work:** 1–2 hours (parallel).\
**Inputs:** `MODEL-DT-BASE.yaml`, `MODEL-RF-BASE.yaml`, unscaled-imputed pipeline branch.\
**Outputs:** `RUN004` (DT) and `RUN005` (RF) logs.\
**Procedure:** Explicitly set DT (`criterion='gini'`, `max_depth=None` or baseline depth limit documented in `D08`, `min_samples_split=2`, `random_state=42`) and RF (`n_estimators=200`, `max_features='sqrt'`, `random_state=42`, `n_jobs=-1`). Track train vs CV gap to spot single-tree overfitting!\
**Planning prompt:** "Compare training score vs CV validation score on unconstrained Decision Tree to document overfitting clearly."\
**Implementation prompt:** "Run `MODEL-DT-BASE` and `MODEL-RF-BASE` through `run_baseline.py`."\
**Human decisions:** `M3` confirms explicit params; `M4` reviews.\
**Version control/evidence:** Commit configs and `RUN004`–`005`.\
**Documentation updates:** `model_registry.csv`.\
**Verification:** Seed fixed; continuous probabilities captured.\
**Common mistakes:** Comparing train accuracy (`100%` on unconstrained DT) against CV accuracy.\
**Recovery:** Log both train and CV columns clearly.\
**Definition of Done:** Single-tree and bagging-ensemble baselines logged.\
**Next:** `STEP-023`.

## STEP-023 — Implement Extra Trees and Boosting baselines (`ExtraTrees` + `GradientBoosting` / `XGBoost`)

**Objective:** Complete randomized-tree and boosting ensemble families.\
**Owner/reviewer/deadline:** `M3` / `M4` / `OPEN`.\
**Prerequisites:** `STEP-019`, `STEP-022`.\
**Effort/parallel work:** 1–2 hours (parallel).\
**Inputs:** `MODEL-ET-BASE.yaml`, `MODEL-GB-BASE.yaml` (and optional `MODEL-XGB-BASE.yaml` / `MODEL-LGBM-BASE.yaml` per `D08`), unscaled-imputed pipeline.\
**Outputs:** `RUN006` (Extra Trees), `RUN007` (Gradient Boosting / XGBoost), optional extra runs.\
**Procedure:** Record `n_estimators`, `learning_rate`, `max_depth`, `subsample`, and `random_state=42`. Explicitly contrast Extra Trees (random split thresholds) vs Random Forest (optimal greedy splits) vs Gradient Boosting (sequential residual fitting) for Report Sec. 9.\
**Planning prompt:** "Confirm boosting learning rate & estimator count run reliably within local compute budget."\
**Implementation prompt:** "Execute `MODEL-ET-BASE` and `MODEL-GB-BASE` (+ optional `XGBoost`) via common runner."\
**Human decisions:** `M3` & `M4` confirm whether `GradientBoostingClassifier`, `XGBClassifier`, or both appear in main 8+ table (`D08`).\
**Version control/evidence:** Commit configs, package version (`xgboost` if used), and `RUN006`–`007`.\
**Documentation updates:** `model_registry.csv`, Report Sec. 9.\
**Verification:** Distinct algorithmic settings verified; zero silent crashes.\
**Common mistakes:** Treating RF and ET as identical; omitting `xgboost` version in `requirements.txt`.\
**Recovery:** Pin exact package version and re-run.\
**Definition of Done:** Randomized and boosting baselines complete.\
**Next:** `STEP-024`.

## STEP-024 — Implement MLP Classifier baseline (Neural Network family)

**Objective:** Satisfy the mandatory neural-network requirement (`Untitled document.pdf` Sec. 3.C) with convergence tracking.\
**Owner/reviewer/deadline:** `M5` / `M4` & `M3` / `OPEN`.\
**Prerequisites:** `STEP-019`.\
**Effort/parallel work:** 1–2 hours (parallel).\
**Inputs:** `MODEL-MLP-BASE.yaml`, scaled pipeline branch.\
**Outputs:** `RUN008` (MLP) CV results, loss/iteration log, convergence record.\
**Procedure:** Use modest tabular architecture suited to `N=712` (e.g., `hidden_layer_sizes=(64, 32)`, `activation='relu'`, `solver='adam'`, `alpha=1e-4`, `early_stopping=True`, `max_iter=500`, `random_state=42`). Capture `n_iter_`, loss curve, and any `ConvergenceWarning`; never suppress warnings.\
**Planning prompt:** "Audit whether `early_stopping=True` carves out a validation slice properly inside the training fold without touching outer CV validation rows."\
**Implementation prompt:** "Execute `MODEL-MLP-BASE` via `run_baseline.py` and log convergence status."\
**Human decisions:** `M5` & `M4` approve architecture and stopping rule.\
**Version control/evidence:** Commit config + `RUN008`.\
**Documentation updates:** `model_registry.csv`, Report Sec. 9.\
**Verification:** `n_iter_` and convergence status recorded across all CV folds; fold-local scaling confirmed.\
**Common mistakes:** Over-parameterizing (`(512, 256, 128)`) on 712 rows; ignoring `ConvergenceWarning`.\
**Recovery:** Tune regularization/max_iter explicitly in `S05` rather than silently hiding baseline non-convergence.\
**Definition of Done:** Neural network baseline traceable and logged.\
**Next:** `STEP-025`.

## STEP-025 — Implement and unit-verify the unified metric script

**Objective:** Guarantee identical, bug-free calculation of all required evaluation metrics and curves across every model.\
**Owner/reviewer/deadline:** `M4` / `M2` / `OPEN`.\
**Prerequisites:** `STEP-013`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** `evaluation_protocol_v1.md` formulas.\
**Outputs:** `src/evaluation/metrics.py`, `tests/test_metrics.py` (with hand-calculated confusion matrix assertion).\
**Procedure:** Compute Accuracy, Dengue-Positive Precision, Dengue-Positive Recall/Sensitivity, Specificity, Positive F1, Macro F1, ROC-AUC, PR-AUC, Brier score, and `TP/FP/FN/TN` counts; assert `y_score` are continuous values (not binary `0/1`); verify division-by-zero safe handling; pass independent hand-computed test case verified by `M2`.\
**Planning prompt:** "Verify positive class `1` aligns with `Dengue Positive` and Specificity uses `TN/(TN+FP)`."\
**Implementation prompt:** "Implement `src/evaluation/metrics.py` and pytest hand-calculation checks."\
**Human decisions:** `M4` & `M2` co-sign metric verification.\
**Version control/evidence:** Commit `metrics.py` and passing pytest output.\
**Documentation updates:** Appendix/Report metric equations.\
**Verification:** `pytest tests/test_metrics.py` passes 100%.\
**Common mistakes:** Passing hard `y_pred` to `roc_auc_score`; flipping Sensitivity and Specificity.\
**Recovery:** Fix `metrics.py` and recompute all baseline tables automatically.\
**Definition of Done:** Verified shared metric engine.\
**Next:** `STEP-026`.

## STEP-026 — Execute full baseline suite (`8+` models) under one frozen protocol

**Objective:** Run all registered baseline estimators end-to-end cleanly using identical folds, `SPLIT001` train set, and `metrics.py`.\
**Owner/reviewer/deadline:** Model owners (`M2`/`M3`/`M5`) + `M4` orchestrates / `OPEN`.\
**Prerequisites:** `STEP-019`–`025`.\
**Effort/parallel work:** 1–3 hours.\
**Inputs:** Frozen `SPLIT001` train split, `MODEL*.yaml`, `run_baseline.py`, `metrics.py`.\
**Outputs:** Consolidated machine-readable `reports/experiments/baseline_cv_results.csv` + per-fold CV OOF scores (held-out `test` partition remains untouched!).\
**Procedure:** Run batch command from clean repo state; log `DS001` hash, `SPLIT001` hash, Git commit, runtime, warnings, and CV Mean ± SD for every metric; preserve any failed or slow candidate explicitly.\
**Planning prompt:** "Check that all 8+ runs report identical `N=712` train CV + `N=153` validation totals and identical metric definitions."\
**Implementation prompt:** "Execute unified baseline runner and write `baseline_cv_results.csv`."\
**Human decisions:** `M4` verifies run completeness.\
**Version control/evidence:** Commit scripts, `baseline_cv_results.csv`, and run logs.\
**Documentation updates:** Tracker, `model_registry.csv`.\
**Verification:** `>=8` models, `>=5` families, `>=1` ensemble, `>=1` neural network all present with identical sample counts.\
**Common mistakes:** Mixing held-out scores with CV scores; dropping an underperforming model silently.\
**Recovery:** Re-run from shared runner if any run diverged.\
**Definition of Done:** Complete comparable baseline dataset available.\
**Next:** `STEP-027`.

## STEP-027 — Build baseline comparison tables/plots and pass `G04`

**Objective:** Summarize baseline performance, check `Set A` vs `Set B` consistency, and certify `G04` before hyperparameter tuning.\
**Owner/reviewer/deadline:** `M4` / `M2` & model owners / `OPEN` (`G04`).\
**Prerequisites:** `STEP-026`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** `baseline_cv_results.csv`, `OOF` CV predictions.\
**Outputs:** `reports/tables/TAB04_baseline_comparison.csv`, `FIG06_baseline_cv_comparison.png`, `FIG07_baseline_roc_pr_cv.png`, `G04` `PASS`.\
**Procedure:** Generate baseline comparison table (Mean ± SD across CV folds) and grouped comparison plots strictly from `baseline_cv_results.csv` (no manual Excel copying!). Analyze Sensitivity vs Specificity tradeoffs across linear, distance, kernel, tree, ensemble, and neural families without declaring a premature final winner.\
**Planning prompt:** "Verify no test-set metrics appear in `TAB04` and all family/count requirements are satisfied."\
**Implementation prompt:** "Generate `TAB04`, `FIG06`–`FIG07` via script and sign `G04`."\
**Human decisions:** Team recommends `>=3` tuning candidates for `STEP-028`.\
**Version control/evidence:** Commit plotting scripts, assets, and `docs/gates.csv` (`G04`).\
**Documentation updates:** Report Sec. 9 & 11 drafts.\
**Verification:** `G04` criteria met (`>=8` models, `>=5` families, unit-checked metrics, zero test access).\
**Common mistakes:** Over-interpreting `0.002` CV ROC-AUC gaps within 1 SD; forgetting to label CV vs Test.\
**Recovery:** Hold `G04` `OPEN` until missing runs/tables are rectified.\
**Definition of Done:** `G04` `PASS` unlocks hyperparameter tuning (`S05`).\
**Next:** `STEP-028`.

---

# S05 — Hyperparameter tuning, explainability and candidate freeze

## STEP-028 — Preregister `>=3` tuning candidates, search grids and budgets (`D08`)

**Objective:** Select at least 3 models from distinct families and lock search spaces, CV strategy, and refit objective prior to optimization.\
**Why:** `Untitled document.pdf` Sec. 3.D requires tuning at least 3 models and comparing before vs after performance; preregistering prevents p-hacking.\
**Owner/reviewer/deadline:** `M4` proposes / `M2`, `M3`, `M5` review / `OPEN`.\
**Prerequisites:** `G04` `PASS`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** `TAB04_baseline_comparison.csv`, compute budget.\
**Outputs:** `src/configs/TUNE_*.yaml` for `>=3` candidates (e.g., **SVM**, **Random Forest**, **Gradient Boosting / XGBoost**, and/or **MLP Classifier** — recommend tuning **4** models covering Kernel, Bagging, Boosting, and Neural families so coverage easily exceeds the minimum 3!), `docs/tuning_plan.md`.\
**Procedure:** Specify parameter grids/distributions (including preprocessing hyperparams like `district` `min_frequency` if tuned inside CV!), `GridSearchCV` / `RandomizedSearchCV(n_iter=...)`, `StratifiedKFold`, refit scoring (`roc_auc` or `f1` per `D05`), and runtime cap. Confirm **only `SPLIT001` train rows (`712`)** enter CV searches, and `val` (`153`) is used strictly to compare tuned candidates & select thresholds.\
**Planning prompt:** "Verify candidate parameter names match `Pipeline` step prefixes (`clf__C`, `prep__...`) and search budgets finish feasibly."\
**Implementation prompt:** "Commit `TUNE_*.yaml` configs and `docs/tuning_plan.md` before executing any search."\
**Human decisions:** All 5 approve candidate list and scoring rule.\
**Version control/evidence:** Pre-run config commit.\
**Documentation updates:** Decision ledger `D08`.\
**Verification:** `>=3` models from distinct families; zero test-set exposure.\
**Common mistakes:** Silently widening grids after viewing outputs without registering an exploratory run; tuning `XGBoost` `early_stopping_rounds` on test data.\
**Recovery:** Log any post-hoc search expansion explicitly as exploratory.\
**Definition of Done:** Frozen tuning protocol committed.\
**Next:** `STEP-029`.

## STEP-029 — Build reproducible tuning runner preserving every CV trial

**Objective:** Implement a deterministic search script logging all candidate parameter combinations, mean/std fold scores, timings, and warnings.\
**Owner/reviewer/deadline:** `M4` / `M2` / `OPEN`.\
**Prerequisites:** `STEP-028`.\
**Effort/parallel work:** 1 hour.\
**Inputs:** `TUNE_*.yaml`, `pipelines.py`.\
**Outputs:** `src/models/run_tuning.py` outputting full `cv_results_.csv`, `best_params.json`, and before/after delta JSON.\
**Procedure:** Configure `GridSearchCV`/`RandomizedSearchCV(..., return_train_score=True, error_score=np.nan)`; log all candidate rows (never keep only `best_params_`!); assert `X_train.shape[0] == 712`.\
**Planning prompt:** "Check that `pre_dispatch` and `random_state` produce deterministic search results."\
**Implementation prompt:** "Implement `run_tuning.py` saving complete `cv_results_` tables and run manifests."\
**Human decisions:** `M4` & `M2` review runner.\
**Version control/evidence:** Commit `run_tuning.py`.\
**Documentation updates:** Experiment registry schema.\
**Verification:** Dry run on tiny test grid logs full candidate table cleanly.\
**Common mistakes:** Overwriting baseline `RUN` artifacts; dropping failed configs from log.\
**Recovery:** Fix logger before official tuning execution.\
**Definition of Done:** Failure-aware tuning runner ready.\
**Next:** `STEP-030`.

## STEP-030 — Execute tuning search for Model 1 (e.g., SVM or Boosting) and audit trials

**Objective:** Complete and inspect the first preregistered hyperparameter search.\
**Owner/reviewer/deadline:** Assigned model owner (`M2` or `M3`) / `M4` / `OPEN`.\
**Prerequisites:** `STEP-029`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** `TUNE_MODEL1.yaml`, `SPLIT001` train (`712` rows) & val (`153` rows).\
**Outputs:** `reports/experiments/TUNE001_*` full CV results, before/after comparison row.\
**Procedure:** Run search cleanly; inspect top-5 vs worst candidates, train-vs-val gap (overfitting check), and whether best parameters sit at grid boundaries. Evaluate baseline vs tuned using **identical CV folds**.\
**Planning prompt:** "Check whether apparent improvement exceeds fold-to-fold standard deviation."\
**Implementation prompt:** "Execute Model 1 search via `run_tuning.py` and archive full `cv_results_`."\
**Human decisions:** `M4` reviews stability & boundary hits.\
**Version control/evidence:** Commit search configs & `TUNE001` summary.\
**Documentation updates:** Tuning log.\
**Verification:** Full candidate grid logged; zero test rows accessed.\
**Common mistakes:** Comparing baseline 5-fold score against tuned 10-fold score.\
**Recovery:** Align CV splitter and rerun if mismatched.\
**Definition of Done:** Model 1 tuned and reviewed.\
**Next:** `STEP-031`.

## STEP-031 — Execute tuning searches for Models 2, 3 (and optional 4)

**Objective:** Complete tuning across remaining preregistered models (`>=3` total tuned models required by `Untitled document.pdf` Sec. 3.D).\
**Owner/reviewer/deadline:** `M3` (RF/GB) & `M5` (MLP) / `M4` coordinates / `OPEN`.\
**Prerequisites:** `STEP-029`–`030`.\
**Effort/parallel work:** 2–4 hours (parallel by estimator).\
**Inputs:** `TUNE_MODEL2.yaml`, `TUNE_MODEL3.yaml` (plus `TUNE_MODEL4.yaml` if tuning 4 models).\
**Outputs:** `TUNE002`, `TUNE003` (+ `TUNE004`) full search logs and best configs.\
**Procedure:** Execute each search cleanly via `run_tuning.py`; inspect convergence warnings (especially MLP hidden layers/alpha/learning rate!), tree depth overfitting gaps, and compute time.\
**Planning prompt:** "Verify all tuned models belong to distinct estimators and satisfy `>=3` requirement."\
**Implementation prompt:** "Execute remaining searches and store complete trial tables."\
**Human decisions:** `M4` confirms completion.\
**Version control/evidence:** Commit search results & manifests.\
**Documentation updates:** `model_registry.csv`, Tracker.\
**Verification:** `>=3` distinct models tuned on identical `SPLIT001` train folds.\
**Common mistakes:** Tuning 3 grids of the same estimator and counting them as 3 models; hiding MLP non-convergence.\
**Recovery:** Tune additional distinct estimator if needed.\
**Definition of Done:** All `>=3` tuning runs archived.\
**Next:** `STEP-032`.

## STEP-032 — Consolidate before/after tuning table, calibration & sensitivity checks

**Objective:** Compare baseline vs tuned CV metrics, inspect probability calibration, and run sensitivity checks on `D06` defects.\
**Owner/reviewer/deadline:** `M4` / `M2` / `OPEN`.\
**Prerequisites:** `STEP-030`–`031`.\
**Effort/parallel work:** 2 hours.\
**Inputs:** `baseline_cv_results.csv`, `TUNE001`–`TUNE003+` logs.\
**Outputs:** `reports/tables/TAB05_tuning_before_after.csv`, `FIG08_tuning_before_after.png`, `FIG09_cv_calibration_and_sensitivity.png`, shortlist memo.\
**Procedure:** (1) Tabulate baseline vs tuned Accuracy, Precision, Dengue Recall/Sensitivity, Specificity, F1, ROC-AUC, PR-AUC, and train-val gap (mean ± SD). (2) Plot OOF reliability curves & Brier scores for shortlisted candidates (`D10`); evaluate isotonic/sigmoid calibration **only inside CV folds** if miscalibrated. (3) Run training-CV **sensitivity checks** (`DEC001`/`DEC003`): compare top shortlist performance when including vs excluding `district`, and with vs without the `14` coerced temperature rows / `2` `fever_days=0` rows so the team knows whether dirty records destabilize predictions!\
**Planning prompt:** "Check whether tuning genuinely improved CV generalization or simply memorized noise."\
**Implementation prompt:** "Generate `TAB05` and `FIG08`–`FIG09` directly from saved JSON/CSV logs."\
**Human decisions:** `M4` proposes top candidate(s) for XAI & freeze.\
**Version control/evidence:** Commit tables, plots, scripts.\
**Documentation updates:** Report Sec. 10 & 11 drafts.\
**Verification:** All numbers match saved logs; zero test leakage.\
**Common mistakes:** Selecting winner solely on highest uncalibrated mean while ignoring fold variance or calibration.\
**Recovery:** Re-run misaligned comparisons under consistent protocol.\
**Definition of Done:** Complete tuning & stability evidence ready.\
**Next:** `STEP-033`.

## STEP-033 — Define explainability (XAI) protocol and OHE feature-mapping rules (`D09`)

**Objective:** Lock XAI explainer choices, background data, OHE-to-original-feature aggregation, and unbiased local case selection before plotting explanations.\
**Why:** Mixed-type `ColumnTransformer` splits categorical fields like `district` and `area_type` into dozens of OHE dummy columns; without aggregation, SHAP plots fragment and mislead readers.\
**Owner/reviewer/deadline:** `M5` / `M2` & `M4` / `OPEN`.\
**Prerequisites:** `STEP-032` candidate shortlist.\
**Effort/parallel work:** 1 hour.\
**Inputs:** Shortlist pipeline(s), transformed feature names.\
**Outputs:** `reports/explainability/XAI_PROTOCOL.md` (`D09` resolved).\
**Procedure:** (1) Specify primary global & local explainer (`SHAP` `TreeExplainer`/`LinearExplainer`/`KernelExplainer`) + secondary validation (`PermutationImportance` on CV validation folds, and optional `LIME` local examples). (2) Specify training-only background sample (e.g., `100` stratified training rows or `k`-means summary for KernelExplainer). (3) Define mathematical rule summing OHE Shapley values per original categorical variable (`sum(phi_j)` across all dummies of `district`, `area_type`, `stagnant_water`, `household_dengue_exposure_14d`) — leveraging Shapley additivity! (4) Lock deterministic OOF local case selection rule (e.g., 1 median-confidence True Positive, 1 True Negative, 1 False Negative / borderline case from CV out-of-fold predictions — never cherry-picked from held-out test!).\
**Planning prompt:** "Verify Shapley sum after grouping OHE dummies equals raw model log-odds/probability offset minus base value."\
**Implementation prompt:** "Write `XAI_PROTOCOL.md` and `src/explainability/ohe_aggregator.py` with additivity unit tests."\
**Human decisions:** `M5`, `M2`, `M4` approve XAI contract.\
**Version control/evidence:** Commit protocol and aggregator tests.\
**Documentation updates:** Decision log `D09`.\
**Verification:** Sum of grouped SHAP values equals total prediction difference from expected base value (`tol <= 1e-6`).\
**Common mistakes:** Running `PermutationImportance` on training fit data (shows training memorization instead of generalization importance); confusing OHE fragment importance with full-feature importance.\
**Recovery:** Fix aggregation/partition and regenerate.\
**Definition of Done:** Verified, unbiased XAI protocol.\
**Next:** `STEP-034`.

## STEP-034 — Generate global & local XAI outputs and audit survey-bias drivers

**Objective:** Produce global feature attributions, local case explanations, and a critical plausibility/bias review for Report Sec. 12 (`Untitled document.pdf` Sec. 3.E).\
**Owner/reviewer/deadline:** `M5` / `M4` & `M1` / `OPEN`.\
**Prerequisites:** `STEP-033`.\
**Effort/parallel work:** 2–3 hours.\
**Inputs:** `XAI_PROTOCOL.md`, shortlisted fitted CV/train pipeline, OOF predictions.\
**Outputs:** `reports/explainability/XAI001.md` (`T07`), `FIG10_shap_global_grouped.png`, `FIG11_permutation_importance_cv.png`, `FIG12_local_explanations_cases.png` (plus optional LIME comparison).\
**Procedure:** (1) Generate global SHAP summary & grouped bar plots mapped back to the 22 original predictors (+ engineered features if `Set B`). (2) Generate permutation importance across CV validation folds. (3) Generate local waterfall/force plots for the pre-selected OOF TP, TN, and FN/borderline records. (4) **Bias & clinical audit:** inspect how heavily the model leans on `early_fatigue` and `early_appetite_loss` (given `RF17`: `0.87%` / `1.81%` raw positivity when `No`) and verify whether `early_abdominal_pain`/`early_diarrhea` carry negative Shapley pushes — explain these transparently as **dataset statistical patterns / possible survey recall bias**, NOT physiological protection!\
**Planning prompt:** "Audit every XAI caption to ensure non-causal wording and exact alignment with transformed feature names."\
**Implementation prompt:** "Execute `src/explainability/run_xai.py` and archive `FIG10`–`FIG12` and `XAI001.md`."\
**Human decisions:** `M5`, `M4`, `M1` review interpretive wording.\
**Version control/evidence:** Commit scripts, `XAI001.md`, `FIG10`–`FIG12`.\
**Documentation updates:** Report Sec. 12 & 14 drafts.\
**Verification:** Additivity check passes; global + local + permutation checks align; zero causal overclaims.\
**Common mistakes:** Treating SHAP values as proof of dengue pathology; leaking test samples into background or local examples.\
**Recovery:** Regenerate solely from training/OOF partitions and retract invalid figure.\
**Definition of Done:** Defensible, audited XAI bundle complete.\
**Next:** `STEP-035`.

## STEP-035 — Hold candidate selection review, freeze threshold & assess `G05`/`G06`

**Objective:** Formally lock the winning model pipeline and decision threshold strictly from training/CV evidence BEFORE opening the held-out test set.\
**Why:** Prevents post-hoc test shopping (`G06` freeze invariant).\
**Owner/reviewer/deadline:** `M4` convenes / all 5 approve / `OPEN` (`G05`, `G06`).\
**Prerequisites:** `STEP-032`, `STEP-034`.\
**Effort/parallel work:** 60 minutes; serialized team decision.\
**Inputs:** `TAB04`, `TAB05`, `FIG09` calibration/sensitivity, `XAI001.md`, `evaluation_protocol_v1.md`.\
**Outputs:** Signed `docs/freeze_manifest.md` recording winning `ModelID`, `RUN`/`TUNE` lineage, `Set A`/`Set B` feature choice, exact hyperparams, locked operating threshold (`0.50` or CV-OOF rule from `D10`), `SPLIT001` hash, selection rationale; `G05` & `G06` `PASS` in `docs/gates.csv`.\
**Procedure:** Review CV sensitivity, specificity, ROC-AUC, PR-AUC, Brier score, XAI clarity, and inference speed; document why the winner outperforms alternatives; verify `test` partition remains unopened; all 5 sign `freeze_manifest.md`.\
**Planning prompt:** "Confirm zero held-out test numbers appear anywhere in the selection rationale."\
**Implementation prompt:** "Commit `docs/freeze_manifest.md` and lock `G05`/`G06` `PASS` before exporting the final frozen pipeline (`train`-fitted `N=712` or `train+val` refit per protocol)."\
**Human decisions:** Unanimous 5-member selection signoff.\
**Version control/evidence:** Git tag `freeze-v1` + `docs/gates.csv`.\
**Documentation updates:** Report Sec. 11 justification.\
**Verification:** `G05` & `G06` `PASS`; exact hyperparameters & threshold immutable.\
**Common mistakes:** Looking at `15%` test scores to break a tie between RF and XGBoost.\
**Recovery:** If test was viewed, mark holdout exploratory and disclose honestly.\
**Definition of Done:** Frozen model choice and threshold locked (`G06` `PASS`).\
**Next:** `STEP-036`.

## STEP-036 — Export frozen pipeline artifact & verify SHA-256 reload parity

**Objective:** Fit the exact frozen pipeline on the approved training partition (`N=712` `train`, preserving exact threshold/calibration validity against `val` `N=153`) once and export a SHA-256-verified `.joblib` artifact.\
**Why:** Guarantee identical preprocessing, encoding, feature engineering, and estimator weights in both final test evaluation (`STEP-044`) and the industry web app (`S06`).\
**Owner/reviewer/deadline:** `M2` & `M5` / `M4` verifies / `OPEN`.\
**Prerequisites:** `G06` `PASS`.\
**Effort/parallel work:** 1 hour.\
**Inputs:** Frozen config from `freeze_manifest.md`, `SPLIT001` train indices (`712` rows).\
**Outputs:** `models/MODEL_FINAL/denguesense_pipeline_v1.joblib`, `models/MODEL_FINAL/model_card.json` (SHA-256, `sklearn` version, 22 raw feature names/order, class order `[0, 1]`, threshold, lineage), reload parity check.\
**Procedure:** Fit frozen pipeline once on `train` (`N=712`); serialize full `Pipeline` (never just the classifier!); compute SHA-256; reload in a fresh Python subprocess and assert identical `predict_proba` on 10 training/synthetic test rows (`max_abs_diff == 0.0`).\
**Planning prompt:** "Confirm the serialized object starts from raw/canonicalized 22-column DataFrame inputs rather than pre-scaled matrices."\
**Implementation prompt:** "Run `src/models/export_frozen.py`, save `.joblib` + `model_card.json`, and run clean-process reload test."\
**Human decisions:** `M4` verifies exported hash matches `G06` config.\
**Version control/evidence:** Commit `model_card.json` and `export_frozen.py` (store `.joblib` per `D14` size/privacy policy).\
**Documentation updates:** `models/registry/model_registry.csv`.\
**Verification:** Fresh-process reload passes exact parity; SHA-256 locked in `model_card.json`.\
**Common mistakes:** Saving `StandardScaler` separately or forgetting `DengueCleaner` inside `.joblib`.\
**Recovery:** Rebuild from `freeze_manifest.md`, update hash, re-verify.\
**Definition of Done:** Hash-verified full pipeline artifact ready for `S06` app & `S07` final test.\
**Next:** `STEP-037`.

---

# S06 — Bilingual industry application and integration

## STEP-037 — Approve app architecture, bilingual UX flow and safety copy (`D13`)

**Objective:** Finalize app framework (`Streamlit` / `Gradio` / `FastAPI`), bilingual screen layout, input schema, and non-diagnostic safety wording before UI coding.\
**Why:** `Untitled document.pdf` Sec. 2 & 3.F require demonstrating realistic practical industry use—a bilingual early-screening triage UI directly serves primary-care workers and citizens in Bangladesh.\
**Owner/reviewer/deadline:** `M5` / `M1` & `M4` / `OPEN`.\
**Prerequisites:** `STEP-012` feature contract, `STEP-036` pipeline card.\
**Effort/parallel work:** 1 hour.\
**Inputs:** OS Sec. 8.2–8.3 rules, `D03` hosting decision.\
**Outputs:** `app/APP_SPEC.md` (`D13` closed) defining Home, Triage Screening Form, Result & Local Explanation, Model Comparison/Performance, and Dataset/Safety Views.\
**Procedure:** Choose framework (`Streamlit` recommended for fast interactive local explanation & multipage clarity); design bilingual English/Bengali form labels mapped cleanly to exact `feature_contract.md` tokens; define synthetic demo presets (`Classic Suspected Case`, `Low-Symptom Febrile Case`, `Warning-Sign Triage Case` — zero real patient records!); specify prominent non-diagnostic disclaimer (`OS Sec. 1.4`) and WHO-aligned clinical red-flag banner (`early_bleeding`, high vomiting/abdominal pain).\
**Planning prompt:** "Audit UI copy to ensure no diagnostic claim, risk exaggeration, or unverified test metric appears prematurely."\
**Implementation prompt:** "Write `app/APP_SPEC.md` with exact field widgets, bounds, and safety disclaimer text."\
**Human decisions:** `M1`, `M4`, `M5` approve copy and deployment mode.\
**Version control/evidence:** Commit `app/APP_SPEC.md`.\
**Documentation updates:** Decision log `D13`, `README.md`.\
**Verification:** Every 22-column field accounted for; disclaimer mandatory before result display.\
**Common mistakes:** Omitting `'Not sure (নিশ্চিত নই)'` option on `household_dengue_exposure_14d` or `stagnant_water`; allowing free-text `district` typos without normalization.\
**Recovery:** Update spec to match `feature_contract.md` 1-to-1.\
**Definition of Done:** Complete, testable bilingual app spec.\
**Next:** `STEP-038`.

## STEP-038 — Build hash-verified inference wrapper (`src/inference/`)

**Objective:** Provide one safe inference module loading `denguesense_pipeline_v1.joblib`, verifying SHA-256, and computing predictions + local explanations.\
**Owner/reviewer/deadline:** `M5` / `M2` / `OPEN`.\
**Prerequisites:** `STEP-036`–`037`.\
**Effort/parallel work:** 2 hours.\
**Inputs:** `denguesense_pipeline_v1.joblib`, `model_card.json`, `XAI001` background.\
**Outputs:** `src/inference/predictor.py` (loads pipeline once, verifies SHA-256, aligns columns by name, enforces locked threshold, returns class label, positive-class score, warning-sign triage flags, and grouped local SHAP/LIME feature contributions).\
**Procedure:** Verify expected SHA-256 on load (fail closed if missing or tampered!); check `classes_ == [0, 1]` before indexing `predict_proba[:, 1]`; verify local explanation aligns with grouped 22-feature schema; never train or fit anything inside `predictor.py`.\
**Planning prompt:** "Confirm the wrapper never duplicates scaling, imputation, or OHE logic outside the serialized `.joblib`."\
**Implementation prompt:** "Implement `src/inference/predictor.py` with fail-closed hash check and structured JSON/dict response."\
**Human decisions:** `M2` checks schema alignment; `M4` checks threshold & class mapping.\
**Version control/evidence:** Commit `src/inference/predictor.py`.\
**Documentation updates:** App architecture docs.\
**Verification:** Direct unit call matches `STEP-036` parity check (`diff == 0.0`).\
**Common mistakes:** Mapping `predict_proba[:, 0]` as Positive; silently bypassing hash mismatch.\
**Recovery:** Fix wrapper and re-run parity.\
**Definition of Done:** Verified shared inference engine.\
**Next:** `STEP-039`.

## STEP-039 — Implement strict bilingual input validation & safe error states

**Objective:** Prevent malformed, out-of-range, or non-numeric user/CSV inputs from causing crashes or silent mispredictions.\
**Why:** Raw survey experience already proved real users enter text like `'Munshiganj'` or numbers like `'8'` into temperature fields (`RF14`).\
**Owner/reviewer/deadline:** `M5` / `M2` / `OPEN`.\
**Prerequisites:** `STEP-037`–`038`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** `feature_contract.md`, `APP_SPEC.md`.\
**Outputs:** `app/validators.py` + `app/tests/test_validators.py` covering cases `A01`–`A14` (`Blueprint Appendix E.2`).\
**Procedure:** Enforce: required 22 column names; whitespace trimming + canonical `district` spelling cleanup (with safe mapping of unseen towns to infrequent/Other); `age` finite bounds (`1`–`120`); `fever_days` (`0`–`30`); `max_temperature_f` (`95.0`–`108.0` °F, with clear option for "Unknown/Not Measured" if user lacks thermometer -> triggers pipeline fold-local imputer cleanly vs rejecting typo `'8'` or `'Munshiganj'` with an actionable error message!); pain scales `0`–`10`; `vomiting_per_day` `0`–`30`; reject `NaN`/`inf` in required numeric fields and malformed CSVs in memory without logging or saving user inputs.\
**Planning prompt:** "Test every invalid condition observed in `Dengue_Raw_Research_Data_v1.csv` (`'Munshiganj'`, `'8'`, `'Dhaka '`, `'Munsiganj'`)."\
**Implementation prompt:** "Implement `app/validators.py` and automated pytest suite `test_validators.py`."\
**Human decisions:** `M5` & `M2` approve validation behavior.\
**Version control/evidence:** Commit validator and tests.\
**Documentation updates:** Report Sec. 13.\
**Verification:** All `test_validators.py` checks pass; zero unhandled tracebacks.\
**Common mistakes:** Silently replacing `'8'` with `8.0` °F in inference instead of rejecting as typo; saving uploaded CSVs to disk.\
**Recovery:** Patch validator and rerun entire `A01`–`A14` suite.\
**Definition of Done:** Predictable, fail-safe input validation verified.\
**Next:** `STEP-040`.

## STEP-040 — Build the multi-view bilingual Streamlit / web interface

**Objective:** Deliver the complete interactive Healthcare triage-support UI connected to `predictor.py` and `validators.py`.\
**Owner/reviewer/deadline:** `M5` / `M1` & `M3` / `OPEN`.\
**Prerequisites:** `STEP-037`–`039`.\
**Effort/parallel work:** 3–5 hours.\
**Inputs:** `APP_SPEC.md`, `predictor.py`, `validators.py`, verified figures/tables.\
**Outputs:** `app/app.py`, `app/assets/` bilingual text & disclaimer, non-sensitive UI screenshots.\
**Procedure:** Build clean, responsive views:
  1. **Home & Triage Brief:** Industry problem, stakeholder workflow, prominent medical disclaimer (`OS Sec. 1.4`).
  2. **Early Dengue Screening:** Bilingual (English / বাংলা) interactive form with one-click synthetic sample presets (no real patient data) + optional schema-checked in-memory batch CSV screen.
  3. **Screening Result & Explanation:** Screening Flag (`Positive Flag` / `Negative Flag` — explicitly NOT a diagnosis), continuous score, threshold context, **Clinical Red-Flag Alert** (e.g., if `early_bleeding == Yes`, `vomiting_per_day >= 3`, or `early_abdominal_pain == Yes`, advise urgent clinical evaluation even if model score were lower!), and **local SHAP/LIME bar/waterfall plot** showing why this prediction occurred.
  4. **Model Performance & Comparison:** Dynamically reads `TAB04`, `TAB05`, and (once `STEP-044` finishes!) `EVAL001` JSON/plots — **display `"Held-out Test Pending G06/EVAL"` before `STEP-044`**, never placeholder numbers!\
  5. **Dataset & Fairness Caveats:** Explains `1,018` records, `71.12%` Dhaka concentration, symptom-only scope, and survey bias.\
**Planning prompt:** "Review visual hierarchy so a non-technical clinic staff member sees the medical disclaimer and next-step clinical guidance before interpreting scores."\
**Implementation prompt:** "Build `app/app.py` calling `src/inference/predictor.py` directly; read performance artifacts dynamically from `reports/`."\
**Human decisions:** `M1`, `M4`, `M5` verify UI accuracy.\
**Version control/evidence:** Commit `app/` code and assets.\
**Documentation updates:** `README.md` run command.\
**Verification:** App renders cleanly across all views with bilingual labels and valid disclaimer.\
**Common mistakes:** Hardcoding test numbers inside `app.py`; displaying probabilities as "92% chance you have dengue" instead of "Model Screening Score (uncalibrated/calibrated benchmark output)".\
**Recovery:** Fix misleading wording and re-bind to dynamic files.\
**Definition of Done:** Functional bilingual app built.\
**Next:** `STEP-041`.

## STEP-041 — Bind app displays to frozen lineage and prepare demo scenarios

**Objective:** Lock model metadata banners (`ModelID`, `SHA-256`, `feature_contract` version, threshold) and verify all demo workflows.\
**Owner/reviewer/deadline:** `M5` / `M4` / `OPEN`.\
**Prerequisites:** `STEP-040`.\
**Effort/parallel work:** 1 hour.\
**Inputs:** `model_card.json`, `TAB04`–`05`, synthetic demo cases.\
**Outputs:** Lineage footer/banner in UI, 3 rehearsed synthetic demo scenarios (`Demo_TP_Febrile`, `Demo_TN_Mild`, `Demo_Warning_Bleeding`), updated screenshots folder.\
**Procedure:** Display exact `ModelID`, `Pipeline SHA-256 (short)`, threshold, and partition labels (`10-fold CV` vs `Held-out Test`); verify batch CSV download/display strips no rows silently.\
**Planning prompt:** "Trace every displayed table/chart in the Performance view to a machine-generated JSON/CSV file."\
**Implementation prompt:** "Bind UI banners to `model_card.json` and save pre-test demo integration log."\
**Human decisions:** `M4` confirms provenance banners.\
**Version control/evidence:** Commit UI integration updates.\
**Documentation updates:** Demo script for `STEP-047`.\
**Verification:** Zero version drift between `model_card.json` and UI banner.\
**Common mistakes:** Showing CV accuracy labeled as "Test Accuracy".\
**Recovery:** Label every metric explicitly by partition.\
**Definition of Done:** Provenance-locked app ready for clean-environment verification.\
**Next:** `STEP-042`.

## STEP-042 — Run clean-clone, parity (`<= 1e-9`) & validation matrix (`G07`)

**Objective:** Prove another teammate can clone, install, test, and run the app identically outside the author's laptop.\
**Owner/reviewer/deadline:** `M2` or `M3` executes clean install / `M5` & `M4` review / `OPEN` (`G07`).\
**Prerequisites:** `STEP-038`–`041`.\
**Effort/parallel work:** 2 hours; must run in a fresh virtual environment by a non-author teammate.\
**Inputs:** `requirements.txt`, `README.md`, `app/`, `denguesense_pipeline_v1.joblib`, test cases `A01`–`A14` (`Appendix E.2`).\
**Outputs:** `reports/app_tests/APP001_parity_and_clean_run.md`, pytest results, `G07` `PASS` in `docs/gates.csv`.\
**Procedure:** (1) Fresh git clone + fresh `venv` + `pip install -r requirements.txt`. (2) Run `pytest` for schema, validator, and `A01`–`A14` parity cases (comparing raw `.joblib` `predict_proba` vs `predictor.py` & app output on 10 fixed inputs -> verify `max_abs_diff <= 1e-9`). (3) Launch app, exercise all 3 synthetic demo presets + invalid inputs (`'Munshiganj'`, `'8'`, malformed CSV), confirm startup hash check, and verify disclaimer.\
**Planning prompt:** "Audit whether any hidden local path, missing dependency, or UI validation hole breaks on a fresh machine."\
**Implementation prompt:** "Run clean-clone setup, execute `A01`–`A14` tests, save parity logs, and sign `G07`."\
**Human decisions:** `M2` & `M4` sign `G07`.\
**Version control/evidence:** Commit `APP001` test report and `docs/gates.csv`.\
**Documentation updates:** Report Sec. 13 screenshots & test table.\
**Verification:** Clean install succeeds with zero unlisted packages; parity `<= 1e-9`; `G07` `PASS`.\
**Common mistakes:** Testing only on `M5`'s pre-configured conda env; forgetting `shap`/`matplotlib` in `requirements.txt`.\
**Recovery:** Update `requirements.txt` / fix bug and re-run entire clean-clone check.\
**Definition of Done:** `G07` `PASS` (note: Performance view updates automatically once `STEP-044` generates `EVAL001`).\
**Next:** `STEP-043`.

---

# S07 — Held-out test, 17-section report, 10-topic slides and submission

## STEP-043 — Reconfirm freeze invariants before opening held-out test

**Objective:** Perform final serialized signoff verifying `G06` freeze integrity before executing the single confirmatory test run.\
**Owner/reviewer/deadline:** `M4` / `M2` & all 5 / `OPEN`.\
**Prerequisites:** `G06` & `G07` `PASS`.\
**Effort/parallel work:** 30 minutes; serialized.\
**Inputs:** `docs/freeze_manifest.md`, `model_card.json`, `SPLIT001.csv`.\
**Outputs:** `reports/evaluations/TEST_AUTH_001.md` signed test authorization note.\
**Procedure:** Verify `denguesense_pipeline_v1.joblib` SHA-256 matches `freeze_manifest.md`, confirm no team member inspected test metrics or changed threshold/features post-`G06`, and lock test script.\
**Planning prompt:** "Confirm exact pipeline SHA-256, `SPLIT001` hash, and frozen threshold before running `eval_final.py`."\
**Implementation prompt:** "Log `TEST_AUTH_001.md` with exact checksums."\
**Human decisions:** All 5 confirm zero test exposure.\
**Version control/evidence:** Commit authorization log.\
**Documentation updates:** Tracker.\
**Verification:** Hashes match 100%.\
**Common mistakes:** Tweaking a hyperparameter right before test and forgetting to log/re-freeze.\
**Recovery:** If any post-freeze change occurred, re-run `G06` cleanly before touching test.\
**Definition of Done:** Held-out evaluation formally authorized.\
**Next:** `STEP-044`.

## STEP-044 — Execute frozen model once on untouched held-out test (`EVAL001`)

**Objective:** Generate final held-out predictions, metrics, curves, calibration, and subgroup checks exactly once.\
**Owner/reviewer/deadline:** `M4` / `M2` / `OPEN`.\
**Prerequisites:** `STEP-043`.\
**Effort/parallel work:** 1–2 hours.\
**Inputs:** `denguesense_pipeline_v1.joblib`, `SPLIT001` test rows (`N=153`, ~`95` Positive / `58` Negative), `metrics.py`.\
**Outputs:** `reports/evaluations/EVAL001_final_test.json`, `TAB06_final_test_metrics.csv`, `TAB07_subgroup_checks.csv`, `FIG13_final_confusion_and_roc_pr.png`, `FIG14_final_calibration.png` (and refresh app Performance view data source!).\
**Procedure:** (1) Run `src/evaluation/eval_final.py` once on test split (`N=153`) at frozen threshold. (2) Compute all metrics with exact numerators/denominators (`TP, FP, FN, TN`). (3) Generate confusion matrix, ROC curve, PR curve, and calibration plot. (4) Compute descriptive subgroup breakdown (`Male vs Female`, `Dhaka vs Non-Dhaka`, `Urban vs Semi-urban/Rural`, `Clean vs Imputed Temperature`) with sample-size warnings. (5) **Hard stop:** do NOT retune or change threshold after viewing `EVAL001`! Also optionally report the `8+` frozen baseline models on test ONLY if clearly labeled secondary descriptive comparison without changing selection.\
**Planning prompt:** "Verify test sample count (`N=153`), positive class (`1`), and zero post-test model alterations."\
**Implementation prompt:** "Execute `eval_final.py`, archive `EVAL001`, generate `TAB06`–`07` and `FIG13`–`14`."\
**Human decisions:** `M4` & `M2` co-sign `EVAL001`.\
**Version control/evidence:** Commit evaluation script, metrics JSON, tables, and figures.\
**Documentation updates:** App Performance view automatically reads `EVAL001`; Report Sec. 11.\
**Verification:** Counts reconcile (`TP+FP+FN+TN == 153`); script outputs match tables and UI 100%.\
**Common mistakes:** Adjusting threshold from `0.50` to `0.42` after seeing test FN count; mislabeling CV numbers as Test.\
**Recovery:** If a pure code bug (e.g., typo in plot axis) is found without changing model/threshold, document and re-run transparently.\
**Definition of Done:** Immutable final held-out evaluation complete.\
**Next:** `STEP-045`.

## STEP-045 — Analyze errors, CV-vs-test gap, uncertainty and dataset limitations

**Objective:** Interpret `EVAL001` honestly—examining False Negatives, False Positives, confidence/bootstrap uncertainty, and real-world limits.\
**Owner/reviewer/deadline:** `M4` & `M1` / `M2` & `M5` / `OPEN`.\
**Prerequisites:** `STEP-044`.\
**Effort/parallel work:** 2 hours.\
**Inputs:** `EVAL001_final_test.json`, anonymized error predictions, `dataset_card.md`, `XAI001`.\
**Outputs:** `reports/evaluations/EVAL001_error_and_limits.md` (feeds Report Sec. 11 & 14).\
**Procedure:** (1) Inspect FN cases (missed dengue positives) and FP cases — check whether misses lack `early_fatigue`/`early_appetite_loss` or have lower temperatures/early presentation. (2) Compute bootstrap 95% confidence intervals on `N=153` held-out metrics (clearly stating single-split bootstrap assumptions) so small-sample uncertainty is transparent. (3) Document structural limits: `71.12%` Dhaka concentration, symptom-only inputs (no CBC/NS1/IgM), `14` defective temperature rows, potential recall bias in early symptoms, unverified `age 14–17` generalizability, single static snapshot (no seasonal/outbreak-wave temporal split).\
**Planning prompt:** "Audit every conclusion to ensure uncertainty and non-generalizability are stated proportionally to `N=153`."\
**Implementation prompt:** "Write `EVAL001_error_and_limits.md` referencing exact `EVAL001` counts and bootstrap seeds."\
**Human decisions:** All 5 review error & limitation conclusions.\
**Version control/evidence:** Commit discussion draft.\
**Documentation updates:** Report Sec. 11 & 14.\
**Verification:** Every metric/count ties to `EVAL001`; zero clinical exaggeration.\
**Common mistakes:** Claiming "100% clinical reliability" from one `N=153` Dhaka-heavy holdout.\
**Recovery:** Temper overclaims before report assembly.\
**Definition of Done:** Evidence-aligned error & limitation narrative approved.\
**Next:** `STEP-046`.

## STEP-046 — Draft and audit the mandatory 17-section PDF report (`Untitled document.pdf` Sec. 5)

**Objective:** Assemble the complete course PDF report strictly matching all 17 required sections, citations, figures, screenshots, contributions, and `<25%` AI declaration.\
**Owner/reviewer/deadline:** `M1` edits & merges; assigned section owners write; all 5 proofread / `OPEN`.\
**Prerequisites:** `G02`–`G07`, `STEP-044`–`045`, verified `>=3` primary references.\
**Effort/parallel work:** Parallel drafting by section; single editor final merge.\
**Inputs:** `TAB01`–`07`, `FIG01`–`14`, `app/` live screenshots, `literature/papers.csv` (`>=3` refs), `contributions.csv`, `ai_use.md`.\
**Outputs:** `reports/releases/COURSE_FINAL/DengueSense_Project_Report.pdf` + editable source + claim-to-asset cross-check.\
**Procedure:** Verify **every single section 1–17** from `Untitled document.pdf` p. 3 exists in exact order:
  1. **Cover Page** (Title, course details, group #, all 5 full names & student IDs);
  2. **Abstract**;
  3. **Industry Background and Problem Statement** (all 5 Sec. 2 points);
  4. **Related Work** (`>=3` verified primary references);
  5. **Proposed Solution and System Architecture**;
  6. **Dataset Description**;
  7. **Exploratory Data Analysis**;
  8. **Data Preprocessing and Feature Engineering**;
  9. **Model Development and Experimental Setup**;
  10. **Hyperparameter Tuning**;
  11. **Experimental Results and Model Comparison**;
  12. **Explainability and Interpretation**;
  13. **Working Application and Industry Relevance** (with screenshots & parity);
  14. **Discussion, Limitations, and Future Work**;
  15. **Individual Team Member Contributions** (dated & signed by all 5);
  16. **AI Usage Declaration** (tools, purposes, affected sections, estimated `%` `<25%`);
  17. **References**.
Cross-check every number in prose against `TAB`/`EVAL` files; run honest `<25%` AI compliance check (`D12`).\
**Planning prompt:** "Audit report against all 17 items in `Untitled document.pdf` Sec. 5 and check consistency across Abstract, Tables, Text, and UI screenshots."\
**Implementation prompt:** "Compile final PDF, verify figure resolution & clickable/complete citations, and store exact source & PDF hash."\
**Human decisions:** All 5 members review and sign Contributions & AI Declaration.\
**Version control/evidence:** Store PDF & source hash in `reports/releases/COURSE_FINAL/`.\
**Documentation updates:** `docs/contributions.csv`, `docs/ai_use.md`.\
**Verification:** All 17 sections present; zero fabricated citations/numbers; AI usage `<25%` backed by log.\
**Common mistakes:** Missing Cover group #/IDs; using `<3` references; forgetting screenshots; numbers differing between tuning table and text.\
**Recovery:** Fix mismatch before presentation & upload.\
**Definition of Done:** Final PDF report verified and frozen.\
**Next:** `STEP-047`.

## STEP-047 — Prepare 10-topic slides, rehearse 5-speaker live demo and submit (`G08`)

**Objective:** Deliver compliant presentation deck, rehearse full-team presentation + live app demo, confirm submission package, and pass `G08`.\
**Owner/reviewer/deadline:** `M1` coordinates; `M5` leads live demo; all 5 speak & review / `OPEN` (`G08`).\
**Prerequisites:** `STEP-042`, `STEP-046`.\
**Effort/parallel work:** 3–5 hours (slide build + rehearsal + final package audit).\
**Inputs:** Frozen report PDF, `app/`, `TEST` screenshots, roster IDs, submission portal instructions (`D03`).\
**Outputs:** Slide deck (covering exact **10 topics** from `Untitled document.pdf` Sec. 6), recorded demo backup video/screenshots, Git release tag `course-final-v1`, submission receipt, `G08` `PASS`.\
**Procedure:** (1) Check **all 5 Mandatory Presentation Instructions** (`Untitled document.pdf` p. 4):
  - All 5 students' **full names & IDs on Title Slide**;
  - All 5 students' **full IDs in a readable footer on EVERY slide**;
  - Every member has an explicit speaking slot explaining their technical work + Q&A prep;
  - Live working application demonstration rehearsed with synthetic cases (`Demo_TP_Febrile`, `Demo_Warning_Bleeding`, invalid-input check) + offline screenshot/local fallback ready;
  - 100% numeric consistency with PDF report.
(2) Confirm slide submission rule (`Untitled document.pdf` notes slides do not need to be submitted unless instructor `D03` overrides). (3) Verify repository release respects `D04`/`D14` exclusions (raw CSV/restricted items excluded if required). (4) Upload PDF report (& approved links) before deadline; save timestamped receipt and SHA-256. (5) Assess `G08`.\
**Planning prompt:** "Audit every slide footer for all 5 full IDs and verify all numbers match `DengueSense_Project_Report.pdf`."\
**Implementation prompt:** "Finalize deck, run end-to-end 5-member rehearsal with live app, upload submission, and archive receipt under `G08`."\
**Human decisions:** All 5 verify submission receipt and contribution/AI signoff.\
**Version control/evidence:** Tag `course-final-v1`, save upload receipt, sign `G08` `PASS`.\
**Documentation updates:** `docs/milestone_evidence.csv`, `docs/gates.csv`.\
**Verification:** Clean demo runs smoothly; every slide footer verified visually; upload receipt archived.\
**Common mistakes:** Footer IDs cut off or omitted on Chart/Demo slides; live app crashing on projector due to missing relative path; forgetting upload receipt.\
**Recovery:** Fix slide master immediately; keep local localhost backup ready.\
**Definition of Done:** `G08` `PASS` — course project complete.\
**Next:** `STEP-048` only if team & supervisor pursue optional post-course publication (`S08`).

---

# S08 — Separate post-course journal-readiness track (optional)

## STEP-048 — Conduct systematic literature search & define publishable gap

**Objective:** Determine whether a genuine scientific contribution exists beyond an 8-model course comparison on `Dengue_Raw_Research_Data_v1.csv`.\
**Owner/reviewer/deadline:** `M1` leads / all + supervisor review / Post-course.\
**Prerequisites:** `G08` `PASS` and supervisor sponsorship.\
**Effort/parallel work:** Multi-week independent screening.\
**Inputs:** Course report, `papers.csv`, PubMed / Scopus / IEEE Xplore / Google Scholar queries.\
**Outputs:** Reproducible search log, PRISMA-style screening sheet, `reports/publication/gap_memo.md`.\
**Procedure:** Screen recent Bangladesh & global dengue ML triage papers; separate symptom-only vs lab-assisted studies; document contradictory findings; define one narrow research question addressing a verified gap.\
**Verification:** Search strings & access dates reproducible; zero unverified "first/SOTA" claims.\
**Next:** `STEP-049`.

## STEP-049 — Resolve minor-age ethics (`age 14–17`), external validation & `TRIPOD+AI` design

**Objective:** Establish whether data provenance, ethical clearance, and validation design can meet Q1/peer-reviewed standards.\
**Owner/reviewer/deadline:** Supervisor + `M4` methods + `M2` data / Post-course.\
**Prerequisites:** `STEP-048` approved gap.\
**Effort/parallel work:** Weeks; **pause analysis until ethics/permissions are confirmed**.\
**Inputs:** `gap_memo.md`, `dataset_card.md`, `TRIPOD+AI` & `PROBAST+AI` guidance.\
**Outputs:** IRB/ethics documentation (explicitly addressing collection protocol, lab gold standard for `dengue_result`, and `n=23` minors aged `14–17`), external/multi-district validation plan (never reusing the exposed `15%` course holdout!), calibration/decision-curve/fairness plan, `PROBAST+AI` bias appraisal.\
**Verification:** Independent validation cohort or nested external evaluation planned; survey recall bias addressed rigorously.\
**Next:** `STEP-050`.

## STEP-050 — Assess venue fit and execute final manuscript go/no-go (`G09`)

**Objective:** Submit a transparent, `TRIPOD+AI`-compliant manuscript to a vetted, scope-appropriate journal — or record an honest `no-go`.\
**Owner/reviewer/deadline:** Corresponding author + supervisor + all authors / Post-course.\
**Prerequisites:** `STEP-048`–`049` complete.\
**Inputs:** Complete post-course study results, target journal author guidelines, indexing/quartile check dated on decision day.\
**Outputs:** `reports/publication/venue_memo.md`, `G09` assessment (`PASS` authorizes submission only; never guarantees acceptance).\
**Verification:** All authors approve authorship/order, data/code availability, conflicts, and AI disclosure; predatory venues avoided.\
**Definition of Done:** `G09` signed (`Go` or `No-Go`).

---

## Final completion and handoff checklist

- [ ] `STEP-001`–`004` (`G01`): Roster/IDs (`D01`), 5-member matrix (`D02`), confirmed dates/rules (`D03`), 5-point Healthcare framing, and repo + `<25%` AI/contribution logs live.
- [ ] `STEP-005`–`011` (`G02`): `D04` provenance/minor-ethics verified; `DS001` SHA-256 intact; `utf-8-sig` loader active; all `14` temp anomalies, `296` `district` whitespaces, `fever_days` edges, and `0` duplicates audited; `>=4` charts + bounded observations reviewed.
- [ ] `STEP-012`–`018` (`G03`): Bilingual `feature_contract.md` locked; `SPLIT001` disjoint; `DEC` cleaning + CV FE ablation complete; fold-local `ColumnTransformer` + `Pipeline` audited leak-free.
- [ ] `STEP-019`–`027` (`G04`): `>=8` models across `>=5` families (incl. ensemble + MLP) run on identical split/CV/unit-checked metrics.
- [ ] `STEP-028`–`036` (`G05`, `G06`): `>=3` training-CV tuned models with before/after tables; global + local XAI mapped back to 22 original predictors + survey-bias notes; candidate & threshold frozen (`G06`); full `.joblib` serialized & hashed.
- [ ] `STEP-037`–`042` (`G07`): Bilingual app loads hashed `.joblib`, validates inputs (`'8'`, `'Munshiganj'` blocked), displays mandatory disclaimer, passes `<= 1e-9` parity & clean-clone tests.
- [ ] `STEP-043`–`047` (`G08`): Single held-out `EVAL001` done once; 17-section PDF report (`>=3` refs, Contributions, `<25%` AI declaration) & 10-topic slides (full IDs in **every slide footer**) consistent; 5-speaker + live demo rehearsed; submission receipt saved.
- [ ] `STEP-048`–`050` (`G09`): Kept strictly post-course; contingent on provenance/IRB & external validation.

---

# Appendix A — Stage-by-stage 10-day work calendar (`01 Dec – 11 Dec 2026`)

Anchored to **`CSE431` Final Deadline: Friday, 11 December 2026** (with internal Thursday, 10 December buffer for final cross-checking & rehearsal):

| Date Window | Stage / Steps | Accountable lead | Required end-of-window evidence |
|---|---|---|---|
| `Tue 01 Dec` | `S01` (`001`–`004`) + `S02` (`005`–`009`) | `M1` + `M2` + all 5 | `scope.md`, `responsibility_matrix.csv`, `course_requirements.md`, `dataset_card.md`, `load_dengue.py`, `TAB01`–`02`, `01_eda_audit.ipynb`, `FIG01`–`05` |
| `Wed 02 Dec` | Close `G02` (`010`–`011`) + `S03` (`012`–`016`) | `M2` + `M1`/`M4` | `eda_observations.md`, `G02`, `feature_contract.md`, `evaluation_protocol_v1.md`, `SPLIT001`, `cleaners.py`, `features.py` ablation |
| `Thu 03 Dec` | Close `G03` (`017`–`018`) + start `S04` (`019`–`024`) | `M2`/`M3`/`M4`/`M5` | `pipelines.py`, `G03` PASS, `metrics.py` unit check, baseline configs & `RUN001`–`008` |
| `Fri 04 Dec` | Finish `S04` (`025`–`027`) | `M4` + `M2` | Unified baseline suite, `TAB04`, `FIG06`–`07`, `G04` PASS |
| `Sat 05 Dec` | `S05` Tuning (`028`–`032`) | `M4` + `M3`/`M5`/`M2` | `TUNE001`–`003+` searches, `TAB05`, calibration & sensitivity checks |
| `Sun 06 Dec` | `S05` XAI & Freeze (`033`–`036`) | `M5` + `M4` + all 5 | `XAI001` (OHE grouped), `FIG10`–`12`, `freeze_manifest.md`, `G05`/`G06` PASS, `.joblib` + SHA-256 |
| `Mon 07 – Tue 08 Dec` | `S06` Bilingual App (`037`–`042`) | `M5` + `M2`/`M4` | Bilingual `app.py`, `validators.py`, `predictor.py`, `A01`–`A14` clean-clone parity (`<= 1e-9`), `G07` PASS |
| `Wed 09 Dec` | `S07` Held-out Test & Draft (`043`–`046`) | `M4` + `M1` + all 5 | `EVAL001` single held-out run, `TAB06`–`07`, `FIG13`–`14`, error/limits analysis, 17-sec PDF draft |
| `Thu 10 Dec (Buffer)` | Final Report & Slides Rehearsal (`046`–`047`) | `M1` + all 5 | Complete 17-section PDF report, 10-topic slides (full IDs in **every footer**), 5-speaker + live demo rehearsal |
| `Fri 11 Dec (FINAL)` | Verification, Upload & Receipt (`047`) | `M1` + all 5 | Final clean-run check, portal upload, timestamped receipt, `course-final-v1` tag, `G08` PASS |
| `Post-11 Dec` | `S08` (`048`–`050`) | Supervisor + all | Literature gap memo, minor-ethics/IRB & external validation plan, `G09` go/no-go |

**Daily cutoff rule:** Every active workday ends with a pushed commit or artifact link + explicit status (`Not Started` | `In Progress` | `Completed`) + blocker tag.

# Appendix B — Group 6 responsibility and review matrix (`D02` pending confirmation)

Names and student IDs are populated from Group 6's roster; finalize or adjust role assignments (`D02`) by team signoff in `STEP-002`:

| Work package | Accountable owner (`D02` proposal) | Independent reviewer | Supporting roles | Evidence owned |
|---|---|---|---|---|
| Project coordination, schedule, industry framing, tracker | `M1` Rakib Mondol (`232-15-146`) | All 5 | All report status | `scope.md`, `milestone_evidence.csv`, `decisions.md` |
| Dataset provenance (`D04`), schema/quality audit, EDA | `M1` Rakib Mondol (`232-15-146`) | `M2`, `M4` | `M5` checks UI labels | `dataset_card.md`, `data_quality_v1.md`, `01_eda_audit.ipynb`, `FIG01`–`05` |
| UTF-8-sig intake, `DEC` cleaners, bilingual contract, `SPLIT001`, domain FE & `Pipeline` factory | `M2` Jahidul Islam (`232-15-258`) | `M4` (leakage audit) | `M1` domain semantics | `load_dengue.py`, `cleaners.py`, `features.py`, `pipelines.py`, `SPLIT001` |
| Linear/Distance/Kernel baselines (**LR, KNN, SVM**) | `M2` Jahidul Islam (`232-15-258`) | `M4` | `M3` | `MODEL-LR/KNN/SVM`, `RUN001`–`003` |
| Tree & Ensemble baselines (**DT, RF, ET, GB/XGB**) + tree tuning | `M3` Sumaiya Islam Trisha (`232-15-700`) | `M4` | `M2` checks shared pipeline | `MODEL-DT/RF/ET/GB`, `RUN004`–`007`, tree `TUNE` runs |
| Neural Network baseline (**MLP Classifier**) + tuning | `M5` Abdur Rahman Nayeem (`232-15-143`) | `M4` & `M3` | `M2` checks scaler | `MODEL-MLP`, `RUN008`, convergence logs |
| Metric contract, tuning orchestration, calibration, sensitivity, frozen `EVAL001` & error analysis | `M4` Sanzida Akter Nupur (`232-15-759`) | `M2` (metric unit check) | Model owners | `metrics.py`, `TAB04`–`07`, `EVAL001`, `freeze_manifest.md` |
| Global/Local XAI (**SHAP/LIME/Permutation**) & OHE aggregation | `M5` Abdur Rahman Nayeem (`232-15-143`) | `M2` feature map, `M4` lineage | `M1` edits clinical prose | `XAI_PROTOCOL.md`, `ohe_aggregator.py`, `FIG10`–`12`, `XAI001` |
| Bilingual industry app (`app/`), validator, parity & clean-clone tests | `M5` Abdur Rahman Nayeem (`232-15-143`) | `M2` clean-clone test, `M4` metric parity | `M1` disclaimer/copy | `app.py`, `validators.py`, `predictor.py`, `APP001` |
| 17-section PDF Report & 10-topic Slides (`<25%` AI + Contributions) | `M1` Rakib Mondol coordinates; assigned section authors | All 5 proofread | `M4` fact-checks stats; `M5` demo | Final PDF, Slides (full IDs in footer), `ai_use.md`, `contributions.csv`, receipt |

# Appendix C — Canonical artifact and registry contracts

Use immutable IDs (`DS001`, `DEC001`, `SPLIT001`, `MODEL-LR-BASE`, `RUN001`, `TUNE001`, `EVAL001`, `XAI001`, `APP001`, `FIG01`, `TAB01`). Never recycle an ID after failure; mark superseded and create a new ID. Keep relative paths in all code (`pathlib.Path`), never personal desktop/C:-drive strings.

| Artifact | Canonical path | Key verification requirement |
|---|---|---|
| Raw data | `data/raw/Dengue_Raw_Research_Data_v1.csv` | Read-only; SHA-256 `2fe2621d...c31` unchanged |
| Feature contract | `docs/feature_contract.md` | Exact 22 predictor order, bilingual maps, `1=Positive` |
| Split manifest | `reports/splits/SPLIT001.csv` | Disjoint `712/153/153` (`70/15/15`) row indices + row SHA-256 |
| Experiment configs | `src/configs/MODEL*.yaml`, `TUNE*.yaml` | Explicit parameters & seeds before execution |
| Run & tuning logs | `reports/experiments/` | Mean ± SD CV metrics + full `cv_results_` |
| Frozen pipeline | `models/MODEL_FINAL/denguesense_pipeline_v1.joblib` | Full fitted pipeline + `model_card.json` SHA-256 |
| XAI artifacts | `reports/explainability/` | OHE-grouped global + OOF local cases + additivity check |
| Final test evaluation | `reports/evaluations/EVAL001_final_test.json` | Single run post-`G06` + `TP/FP/FN/TN` + subgroups |
| App test matrix | `reports/app_tests/APP001_parity_and_clean_run.md` | `A01`–`A14` pass + `diff <= 1e-9` |
| Submission bundle | `reports/releases/COURSE_FINAL/` | 17-sec PDF + slide deck + upload receipt |

# Appendix D — Mixed-type estimator-specific control points

| Estimator | Explicit settings required | Mixed-type Pipeline branch | Critical reviewer check |
|---|---|---|---|
| **Logistic Regression** | `solver`, `penalty`, `C`, `max_iter`, `class_weight`, `random_state` | `SimpleImputer(median)` + `StandardScaler` + `OHE` | Did `lbfgs` converge cleanly? Are OHE rare districts stable? |
| **KNN** | `n_neighbors`, `weights`, `metric`, `p` | `SimpleImputer(median)` + `StandardScaler` + `OHE` | Are `age`/`temperature` scaled so they don't swamp binary symptoms? |
| **SVM** | `kernel`, `C`, `gamma`, `class_weight`, `probability`, `random_state` | `SimpleImputer(median)` + `StandardScaler` + `OHE` | Is ROC-AUC computed from continuous scores (`predict_proba`/`decision_function`)? |
| **Decision Tree** | `criterion`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `class_weight`, `random_state` | `SimpleImputer(median)` + unscaled numeric + `OHE` | Is train vs CV gap reported so single-tree overfitting is transparent? |
| **Random Forest** | `n_estimators`, `max_depth`, `max_features`, `min_samples_leaf`, `class_weight`, `random_state` | `SimpleImputer(median)` + unscaled numeric + `OHE` | Are all random parameters fixed; do OHE dummies preserve feature names? |
| **Extra Trees** | `n_estimators`, `max_depth`, `max_features`, `bootstrap`, `random_state` | `SimpleImputer(median)` + unscaled numeric + `OHE` | Is randomized-split behavior explained distinctly from Random Forest? |
| **Gradient Boosting / XGBoost** | `n_estimators`, `learning_rate`, `max_depth`, `subsample`, `random_state` (+ `eval_metric` if XGB) | `SimpleImputer(median)` + unscaled numeric + `OHE` | Are runtime, learning-rate/overfit controls, and package version logged? |
| **MLP Classifier** | `hidden_layer_sizes`, `activation`, `solver`, `alpha`, `learning_rate_init`, `early_stopping`, `max_iter`, `random_state` | `SimpleImputer(median)` + `StandardScaler` + `OHE` | Did training converge (`n_iter_ < max_iter`)? Are warnings disclosed? |

# Appendix E — Metric definitions and bilingual app validation matrix

## E.1 Metric contract checklist (`1 = Dengue Positive`, `0 = Dengue Negative`)

- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)` (always benchmarked alongside `61.89%` majority prevalence!).
- **Dengue-Positive Precision:** `TP / (TP + FP)`.
- **Dengue-Positive Recall (Sensitivity):** `TP / (TP + FN)` (report `FN` count & denominator; primary screening safety metric).
- **Specificity:** `TN / (TN + FP)` (report `FP` count & denominator).
- **F1-Score (Positive & Macro):** Report Positive-class `F1` explicitly; separate Macro-F1 column if included.
- **ROC-AUC & PR-AUC:** Over continuous probability/decision outputs, never binary `0/1` class predictions.

## E.2 Minimum bilingual app validation matrix (`A01`–`A14`)

| Case | Input condition | Expected behavior | Evidence |
|---|---|---|---|
| `A01` Valid English/Bengali record | Complete 22 fields within biological bounds | Screening flag, score, warning check, local SHAP plot, disclaimer | Screenshot + JSON |
| `A02` Missing required field | Omit `fever_days` or symptom in batch CSV | Reject clearly naming missing field; model not called | Pytest output |
| `A03` Extra unknown column | Unexpected column in CSV | Reject or drop safely per documented policy; never predict blindly | Pytest output |
| `A04` Reordered CSV columns | Valid 22 names in shuffled order | Align explicitly by column name from `feature_contract.md` | Pytest output |
| `A05` Non-numeric temperature (`'Munshiganj'`) | Text string in `max_temperature_f` (mirroring raw row `467`) | Clear validation error rejecting non-numeric entry (not silent `NaN`!) | Pytest + screenshot |
| `A06` Out-of-range temperature (`'8'`) | Implausible temp `<95` or `>108` °F (mirroring raw row `264`) | Clear error prompting `95–108` °F range (or explicit Unknown toggle) | Pytest output |
| `A07` `NaN`/`Infinity` input | Non-finite numeric input | Reject cleanly unless explicit "Not Measured" option selected | Pytest output |
| `A08` Dirty district whitespace/casing | `'Dhaka '` or `'gazipur'` or `'Munsiganj'` | Canonicalized cleanly (`'Dhaka'`, `'Gazipur'`, `'Munshiganj'`) matching training | Pytest output |
| `A09` Unseen district (`'Sylhet'`) | Valid district rare/unseen in training | Routed cleanly to infrequent OHE category via `handle_unknown` without crash | Pytest output |
| `A10` Clinical red-flag trigger | `early_bleeding = Yes` or `vomiting_per_day >= 3` | Prominent clinical warning-sign alert displayed regardless of score | Screenshot |
| `A11` Missing `.joblib` artifact | Model file removed | App fails closed with clear error; zero unapproved fallback | Log |
| `A12` Hash mismatch | Tampered `.joblib` bytes | Startup fails closed on SHA-256 mismatch | Pytest log |
| `A13` Pipeline parity | 10 fixed inputs via direct `.joblib` vs `app/` inference | Identical predicted class & score (`max_abs_diff <= 1e-9`) | Parity table |
| `A14` Disclaimer & privacy | Home, Screening, Result views + CSV upload | Non-diagnostic notice visible; uploaded CSV never saved to disk | Screenshot + audit |

# Appendix F — 17-section Report & 10-topic Presentation evidence map

| Report Sec. (`Untitled document.pdf` Sec. 5) | Slide Topic (Sec. 6) | Evidence artifact source | Primary owner / reviewer |
|---|---|---|---|
| 1. Cover Page (Title, Course, Group #, 5 Names & IDs) | 1. Title, Industry & 5 Names/IDs (+ IDs in **every slide footer**) | `docs/scope.md` | `M1` / all 5 |
| 2. Abstract | *(Summary)* | `TAB04`–`06`, `EVAL001` | `M1` / `M4` |
| 3. Industry Background & Problem Statement | 2. Industry Problem, Objectives & Solution | `docs/scope.md` (5 Sec. 2 bullets) | `M1` / all 5 |
| 4. Related Work (`>=3` refs) | *(Context)* | `reports/literature/papers.csv` | `M1` / `M4` |
| 5. Proposed Solution & System Architecture | 2. Proposed Solution | Architecture diagram, `pipelines.py` | `M3` / `M2` |
| 6. Dataset Description | 3. Dataset, EDA & Preprocessing | `dataset_card.md`, `TAB01`, `DS001` hash | `M1` / `M2` |
| 7. Exploratory Data Analysis | 3. Dataset, EDA & Preprocessing | `01_eda_audit.ipynb`, `TAB02`, `FIG01`–`05`, `eda_observations.md` | `M1` / `M4` |
| 8. Data Preprocessing & Feature Engineering | 3–4. Preprocessing & Feature Engineering | `feature_contract.md`, `DEC001`–`005`, `TAB03` FE ablation, `G03` | `M2` / `M4` |
| 9. Model Development & Experimental Setup | 4. FE & Model Development | `SPLIT001`, `evaluation_protocol_v1.md`, `MODEL*.yaml`, `RUN001`–`008` | `M2`/`M3`/`M5` / `M4` |
| 10. Hyperparameter Tuning | 5. Hyperparameter Optimization | `TUNE001`–`003+`, `TAB05`, `FIG08` | `M4` / model owners |
| 11. Experimental Results & Model Comparison | 6. Model Comparison & Evaluation | `TAB04`–`07`, `EVAL001`, `FIG06`–`09`, `FIG13`–`14` | `M4` / `M2` |
| 12. Explainability & Interpretation | 7. Explainability & Interpretation | `XAI001.md`, `FIG10`–`12`, survey-bias notes | `M5` / `M2` & `M4` |
| 13. Working Application & Industry Relevance | 8. Working Application Demo & 9. Benefits | `app/`, `APP001` parity/tests, UI screenshots | `M5` / `M1` & `M2` |
| 14. Discussion, Limitations & Future Work | 9. Industry Benefits & Limitations | `EVAL001_error_and_limits.md`, Dhaka/symptom limits | `M4` & `M1` / all 5 |
| 15. Individual Team Member Contributions | 10. Individual Contributions | `docs/contributions.csv` | `M1` / all 5 confirm |
| 16. AI Usage Declaration (`<25%`) | 10. AI Usage Declaration | `docs/ai_use.md` | `M1` / all 5 confirm |
| 17. References | *(Footer / Refs)* | Verified DOIs/URLs (`>=3`) | `M1` checks all |

# Appendix G — Publication-readiness stop rules (`S08` / `G09`)

Only after `G08`: (1) Verify primary literature gap (`STEP-048`); (2) Obtain IRB/ethics clearance & verify diagnostic gold standard + minor consent (`age 14–17`, `n=23`); (3) Secure multi-district/external or temporal validation cohort rather than reusing the exposed course test set; (4) Complete `PROBAST+AI` & `TRIPOD+AI` reviews including calibration & survey-bias sensitivity checks; (5) Vetted target journal fit checked on decision day; (6) Unanimous author & supervisor signoff (`G09`).

# Appendix H — Session note and gate assessment templates

## H.1 Work-session note
```text
STEP / session ID:
Date and timezone:
Owner / reviewer:
Input IDs & SHA-256 hashes:
Git commit & environment revision:
Actions completed:
Output paths:
Verification evidence & status (Not Started / In Progress / Completed):
Decisions / deviations:
Blocker & next handoff:
```

## H.2 Gate assessment
```text
Gate ID & date:
Assessors:
Exact artifact/split/model versions reviewed:
Criterion-by-criterion evidence links:
Unresolved issues & impact:
Outcome (PASS / FAIL / OPEN / STALE):
Approvers & authorized next STEP:
```

*End of DengueSense Project Execution Blueprint — 50 focused steps across eight stages.*
