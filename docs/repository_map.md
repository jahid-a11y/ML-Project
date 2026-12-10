# Repository Artifact Map (`docs/repository_map.md`)

Maps every canonical artifact from the OS/Blueprint to actual workspace paths (`v1.1.0`, `2026-12-01`).

| Artifact | Actual Path | Git Tracking Policy (`D14` default) |
|---|---|---|
| Governing OS & Blueprint | `DENGUESENSE_RESEARCH_OPERATING_SYSTEM.md`, `DENGUESENSE_PROJECT_EXECUTION_BLUEPRINT.md` | Tracked in Git |
| Immutable raw CSV (`DS001`) | `data/raw/Dengue_Raw_Research_Data_v1.csv` | Tracked in public Git repo (`https://github.com/jahid-a11y/ML-Project.git`) per `D14` & Mendeley open-access source (`D04`) |
| Governance & planning docs | `docs/` | Tracked in Git |
| Source modules | `src/{data,preprocessing,models,evaluation,explainability,inference,configs}/` | Tracked in Git |
| Bilingual app & tests | `app/`, `tests/` | Tracked in Git |
| Experiment & evaluation outputs | `reports/{figures,tables,experiments,evaluations,explainability,app_tests,literature}/` | Tracked in Git (omit row-level sensitive dumps if restricted by `D04`) |
| Course report & presentation slides | `reports/releases/COURSE_FINAL/` (`*.pptx`, `*.tex`, `*.pdf`, `*.zip`) | Ignored (`.gitignore` — kept local only, never uploaded to GitHub) |
| Post-course manuscript home | `reports/publication/` | Ignored (`reports/publication/` in `.gitignore`) |
