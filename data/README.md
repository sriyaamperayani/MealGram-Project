# Calorie data — source and status

## Verdict: there is no real calorie source in the original repo

Checked 2026-11-30 (commit `0247935`):

* `search_code` for `kcal` / `USDA` in the repo: **0 hits**.
* `search_code` for `nutrition`: 1 hit — the root README's
  "Future Improvements" section, admitting nutritional
  information is missing.
* `DATASET-INFO-JSON-FILES/ds_info.json` is plain TensorFlow
  Datasets Food-101 metadata (citation, 75,750 train / 25,250
  validation, image + label features only). It contains **no**
  calorie field — despite its README claiming it holds
  "Calorie information for different food categories".
* The report PDF contains no calorie table, no USDA/nutrition
  source, and no numeric calorie values.
* The only calorie numbers in the repo are the dummy formula in
  the main notebook, cell 39:
  ```python
  # Dummy calorie data (replace with your actual calorie data)
  calorie_data = {i: 100 + i * 10 for i in range(101)}
  ```
  Class 0 → 100 kcal, class 1 → 110 kcal, …, class 100 → 1,100 kcal.
  The number is purely the class index; it has no relationship
  to the food. The comment itself says to replace it.

## How to fill `calories.json` honestly

1. Take the class list in `food_classes.json` — the 101 Food-101
   labels in TFDS index order. **Do not reorder it.**
2. For each class, pick the closest USDA FoodData Central entry
   (prefer Foundation Foods, else SR Legacy) using the free
   FDC API (free API key) or the downloadable FDC CSV.
   Record per class: Food-101 label, matched FDC food name,
   FDC ID, **kcal per 100 g**, data type, retrieval date.
   Do not hand-type values from memory.
3. Basis: display **kcal per 100 g** as the primary number.
   A per-serving number may be added only with an explicit
   `serving_g` and a source — the model does not estimate
   portion size (the original README itself lists portion-size
   estimation as future work), so any per-serving figure is an
   assumption and must be labelled "estimate".
4. Do not claim the old README's "±20% error margin of standard
   references" until the table is validated against a second
   source for a sample of dishes.

## Current state of `calories.json`

Filled 2026-12-01 from USDA FoodData Central: **92 of 101 entries**.
Source: the official FDC downloadable CSVs — SR Legacy (2018-04)
and Survey / FNDDS (2024-10-31) — matched by food name, with
Energy (kcal per 100 g) taken verbatim. Spot-checked live via
the FDC API (`/fdc/v1/food/<fdcId>`, DEMO_KEY): 13 entries
checked across the batches, all matched the CSV values exactly.
(The plural `/foods/<id>` path returns 404 — use the singular
`/food/<id>` path.)

**9 unmatched — left null, no value fabricated:** beef_carpaccio,
beet_salad, cannoli, cheese_plate, macarons, panna_cotta, poutine,
shrimp_and_grits, takoyaki. No close FDC entry exists for these
in SR Legacy or Survey, so `app.py` shows no calorie number for
them.

**Approximate entries** (closest generic FDC entry used; see
`fdc_food_name` for the exact match): gyoza → fried wonton/
potsticker, lobster_bisque → generic cream bisque, greek_salad →
no-dressing, risotto → rice pilaf, sashimi → generic raw fish,
seaweed_salad → pickled seaweed, spaghetti_carbonara → pasta with
cream sauce and meat, spring_rolls → fried egg rolls, tuna_tartare
→ raw yellowfin tuna, croque_madame → ham-and-cheese sandwich,
fish_and_chips → fried cod only (no chips), lobster_roll_sandwich
→ lobster salad (no bun), peking_duck / pizza / pad_thai / paella
use the closest named FNDDS prepared-food entries. Serving
figures, where present, are estimates from a named FDC portion
only — the model does not measure portion size.
