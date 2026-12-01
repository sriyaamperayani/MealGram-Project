# Proposed restructure (to apply when the drafts are pushed)

The current repo has only a README at root plus five ALL-CAPS
folders with spaces in three of the names. That breaks scripts,
looks unprofessional, and hides the fact that there is no
runnable app. Rename / move, with no content loss:

| Current | Proposed |
|---|---|
| `MAIN GOOGLE COLAB FILES/` | `notebooks/` — `calorie_estimator_final_submission.ipynb`, `Ablation_Studies.ipynb` (re-save with outputs cleared to shrink them; keep as archival) |
| `DATASET-INFO-JSON-FILES/` | `data/` — `food101_ds_info.json` (renamed from `ds_info.json`), plus new `food_classes.json`, `calories.json`, `README.md` (correcting the false calorie claim) |
| `MODEL-INFERENCES-IMAGES/` | `assets/inference/` — `mac-and-cheese.png`, `pizza.png`, `hamburger.png`, `huggingface-ui.png`, `huggingface-files.png` (descriptive names); delete its redundant README or fold it into the root README |
| `PROJECT PRESENTATION SLIDE/` | `docs/presentation/MEAL-GRAM.pptx` |
| `PROJECT-REPORT/` | `docs/report/MealGram-Project-Report.pdf` (also fix the space in the PDF filename) |

New files at root (drafts in this folder):
`app.py`, `train.py`, `requirements.txt`, `LICENSE`, `.gitignore`,
`models/README.md`, `tests/test_predict.py`, `DECISIONS.md`,
and this file.

Do the renames with `git mv` so history is preserved.
Do NOT commit model weights (`models/*.h5`, `models/*.keras` —
see `.gitignore` and `models/README.md`).
