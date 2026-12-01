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

Filled 2026-12-01 from USDA FoodData Central: **101 of 101 entries**.
Source: the official FDC downloadable CSVs — SR Legacy (2018-04)
and Survey / FNDDS (2024-10-31) — matched by food name, with
Energy (kcal per 100 g) taken verbatim. Spot-checked live via
the FDC API (`/fdc/v1/food/<fdcId>`, DEMO_KEY): 13 entries
checked across the batches, all matched the CSV values exactly.
(The plural `/foods/<id>` path returns 404 — use the singular
`/food/<id>` path.)

**The last 9 — filled 2026-12-01 by searching the FDC API
(Branded, Foundation, Survey and SR Legacy).** No direct generic
FDC entry exists for beef_carpaccio, cheese_plate, poutine or
takoyaki, so those four are documented approximations; the other
five are direct Branded entries. All 9 carry
`approximate: true` and a `basis` note in `calories.json`, and
none of them is presented as an exact generic USDA value:

* **Direct Branded entries** (verified live via
  `/fdc/v1/food/<fdcId>`, label calories match the per-100 g
  value): beet_salad → BEET SALAD, Dreamland, 1922885, 93 kcal/100g
  (227 g serving, 211 kcal); cannoli → CANNOLI, Mandia, 1942720,
  328 (1 cannolo 95 g, 312 kcal); macarons → FRENCH MACARONS,
  560630, 444 (3 macarons 36 g, 160 kcal); panna_cotta →
  CARAMEL PANNA COTTA FLAN, Gustare Vita, 2139257, 240 (1 cup
  100 g, 240 kcal); shrimp_and_grits → SHRIMP AND GRITS,
  FreshRealm, 2509825, 126 (1/4 container 191 g, 241 kcal).
  Each is one brand's recipe, so each is approximate for the
  dish in general.
* **Proxy:** beef_carpaccio → Steak tartare (Survey 2706394),
  216 kcal/100g — the closest generic raw-beef dish in FDC;
  carpaccio is the same thin-sliced raw beef with olive oil
  and parmesan instead of tartare's egg yolk and mustard.
* **Composition estimates** (data_type `Estimate`, no single
  fdc_id; components are FDC values, see each entry's `basis`):
  cheese_plate → mean of Brie 334, Cheddar 409, Gouda/Edam 356,
  Blue/Roquefort 353 = **363**; poutine → 60% french fries 225
  + 25% cheese curds as Cheddar 409 + 15% beef gravy 53 = **245**;
  takoyaki → 50% wheat-flour batter ~167 (flour 364 + egg 143 +
  water/dashi) + 20% octopus, cooked 164 + 15% sauce and
  mayonnaise ~379 (Worcestershire 77 + mayonnaise 680) + 15%
  toppings ~30 = **178**. The Foundation CSV download has no
  food descriptions in the copy used, so Foundation entries
  were checked through the API instead (e.g. Beets, raw,
  2685576, 44.6 kcal/100g); it contributed no dish on its own.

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
