# DJDR_FGU

**Joint data refresh scheduling for university early-warning systems**

[الدليل العربي](README_AR.md) · [Methods](METHODS.md) · [النتائج](RESULTS_AR.md) · [Evidence](evidence/) · [Figures](evidence/figures/)

When only two of five data feeds can be refreshed, which pair best preserves the alert list an adviser would see with fully current data? This project replays simulated delays on Open University records. The scheduler learns how feeds interact using Möbius inversion, penalises uncertain gains and can revert to oldest-first scheduling for unfamiliar modules or distribution shifts.

## What changed on day 56?

The table reports the percentage of active registrations whose alert status differs from the fully refreshed reference. Lower values indicate greater agreement. The two policies faced identical independent delays and a two-feed budget across five historical splits and 30 paired draws.

| Cohort | Alert rule | Oldest first | Joint scheduler |
|:--|:--|--:|--:|
| 2014B | Fixed threshold | 5.039% | 3.746% |
| 2014J | Fixed threshold | 3.836% | 3.215% |
| 2014B | 20% per module | 5.794% | 4.278% |
| 2014J | 20% per module | 4.749% | 3.902% |

[Source rows](evidence/primary.csv) · [Paired contrasts](evidence/tests.csv) · [Calibration and discrimination](evidence/references.csv)

![Disagreement with fully refreshed alerts as the refresh budget increases](evidence/figures/01_budget.png)

Agreement measures decision stability. A consistent alert can still be wrong about withdrawal. These results cover two presentations at one institution with simulated delays. Each replay starts independently.

## Verify the archive

Use a fresh Python 3.12 environment from the repository root. These checks require no student data.

```sh
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# Windows PowerShell users can instead run .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v
python run.py --verify --out evidence
```

The verifier checks SHA-256 hashes of 191 archived outputs and 11 distributed scripts. The manifest tracks the scripts as packaged here. The per-split checkpoints retain the original execution fingerprints. Packaging changes cover naming, the default output directory, manifest metadata and SVG identifier generation. The recorded measurements, figures and [test log](unit_tests.log) are unchanged.

## Run the experiment

Download the [Open University Learning Analytics Dataset](https://doi.org/10.24432/C5KK69) from UCI (Kuzilek, Hlosta and Zdrahal, [dataset paper](https://doi.org/10.1038/sdata.2017.171)). Extract the original CSVs into `OULAD/`, unpacking any nested archives. The expected files are `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `courses.csv`, `assessments.csv`, `studentAssessment.csv` and `vle.csv`.

```sh
# Quick pipeline check for one cohort
python run.py --data OULAD --out smoke --quick --cohorts 2014B
# Full paired evaluation
python run.py --data OULAD --out results --workers 2
# Resume an interrupted local run with the same configuration
python run.py --data OULAD --out results --workers 2 --resume
```

Use a fresh output directory for each configuration. Keep raw records, caches and individual decisions local. The published evidence excludes those inputs and cannot serve as a resume directory.

## Research map

| Question | Start here |
|---|---|
| Which records and features were available? | [Data preparation](data.py) and [predictor](model.py) |
| How are refresh actions selected? | [Scheduler](scheduler.py) and [evaluation](evaluate.py) |
| How are runs coordinated and timed? | [Experiment](experiment.py), [runner](run.py) and [benchmark](benchmark.py) |
| How are estimates checked and displayed? | [Analysis](analysis.py), [audit](checks.py), [tests](test_research.py) and [plots](figures.py) |
| Which settings generated the archive? | [Protocol](evidence/protocol.json), [manifest](evidence/manifest.json) and [run checks](evidence/checks.csv) |

## Citation

Ammar Chahid Moustapha. *Möbius-Based Joint Data Refresh Scheduling for Budget-Constrained University Early-Warning Systems*. Research software and aggregate results. Cite the Git commit used in your analysis and credit OULAD separately.
