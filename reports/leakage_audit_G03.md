# Leakage Audit & Gate `G03` Assessment (`STEP-018`)

- **Date:** `2026-12-01`
- **Auditor (`M4`):** Sanzida Akter Nupur (`232-15-759`) | **Builder (`M2`):** Jahidul Islam (`232-15-258`)
- **Dataset (`DS001`):** `data/raw/Dengue_Raw_Research_Data_v1.csv` (`2fe2621d...c31`)
- **Split (`SPLIT001`):** `reports/splits/SPLIT001.csv` (`70/15/15` stratified: `train=712`, `val=153`, `test=153`, seed `42`)

## Leakage Invariant Checklist

| # | Audit Question | Verification Evidence | Result |
|---|---|---|---|
| 1 | Was the `70/15/15` split (`712 / 153 / 153`) created before any learned preprocessing? | `src/data/make_split.py` splits raw indices directly from `load_raw_dengue()`; `test_split001_is_70_15_15_disjoint_and_stratified` PASSED | `PASS` |
| 2 | Do learned transforms (`SimpleImputer`, `StandardScaler`, `OneHotEncoder(min_frequency=5)`) fit strictly inside training folds? | `src/preprocessing/pipelines.py` encapsulates all transforms inside `Pipeline`; `test_pipeline_fit_is_strictly_fold_local_without_leakage` proves injecting `age=999` & unseen `'Sylhet_Unseen_Test'` in `val` leaves fitted statistics identical | `PASS` |
| 3 | Are row-wise cleaners & domain FE strictly stateless/intra-row? | `DengueCleaner` (`DEC001`–`004`) uses fixed biological `[95, 108]` °F bounds & static dictionaries; `DengueFeatureEngineer` runs row-wise post-imputer | `PASS` |
| 4 | Was Feature Engineering (`Set A` vs `Set B`) selected without touching `val` or `test`? | `src/preprocessing/ablate_fe.py` ran 5-fold CV strictly on `train` (`N=712`). `Set A` (`36` cols) slightly outperformed `Set B` (`41` cols) with lower fold variance on both LR (`0.9775` vs `0.9761` acc; `0.9930` vs `0.9929` AUC) and RF (`0.9719` vs `0.9705` acc; `0.9950` vs `0.9942` AUC) -> **`Set A` selected (`D07`)** | `PASS` |
| 5 | Are `test` (`N=153`) labels/metrics locked and uninspected? | No model has been evaluated on `val` or `test` yet (`S04` pending) | `PASS` |

**Gate Outcome:** **`G03 PASS`** — Authorized to proceed to `S04` (`STEP-019`–`027`: `8+` baseline models across `>=5` families).
