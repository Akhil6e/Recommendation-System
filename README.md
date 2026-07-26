# Sequential Recommendation System — MovieLens 100k

A classical collaborative-filtering baseline vs. a GRU-based sequential
model for next-item recommendation, evaluated with a rigorous, shared
ranking-metric harness, served via FastAPI, and demoed in Streamlit.

**TL;DR:** SVD (biased matrix factorization) treats a user's history as
an unordered bag of ratings. A GRU that frames recommendation as
*next-item prediction* over the user's interaction sequence beats it
decisively — **NDCG@10 0.087 vs. 0.011 (7.9×)**, **MRR 0.070 vs. 0.009
(8×)** — by exploiting the one signal SVD structurally can't see: order
and recency.

---

## 1. Problem

Most classical recommenders (matrix factorization, item-based CF) treat
a user's interaction history as an unordered set: *what* a user liked,
not *in what order*. But recommendation is fundamentally a sequential
problem — what a user watches next depends heavily on what they just
watched, not just their all-time taste profile. This project builds
both kinds of model on the same dataset and measures the gap directly.

## 2. Dataset

**MovieLens 100k** (`ml-100k`): 100,000 ratings from 943 users on 1,682
movies (1–5 stars), downloaded from GroupLens via `src/data/download.py`.

| Stat | Value |
|---|---|
| Users | 943 |
| Items | 1,682 |
| Interactions | 100,000 |
| Sparsity | 93.7% |
| Interactions/user | min 20, median 65, mean 106, max 737 |

Rating distribution skews positive (3★ and 4★ dominate):

| Rating | 1★ | 2★ | 3★ | 4★ | 5★ |
|---|---|---|---|---|---|
| Count | 6,110 | 11,370 | 27,145 | 34,174 | 21,201 |

![Interactions per user](plots/interactions_per_user.png)

**Note on cold start and this dataset:** ml-100k is pre-filtered by
GroupLens so *every* user already has ≥20 ratings — with the configured
`min_interactions_per_user: 5` threshold, the low-interaction cold-start
bucket is **empty by construction** on this dataset (0 of 943 users).
Cold start is still fully implemented and is exercised the way it
actually matters in production: an **unrecognized `user_id` at serving
time** (see Section 6), which the low-interaction bucket would also
route to the same fallback if it were ever non-empty on a sparser
dataset. This is called out explicitly rather than glossed over.

## 3. Approach

### 3.1 Baseline: SVD (classical collaborative filtering)

Biased matrix factorization (`scikit-surprise`'s `SVD`, 100 latent
factors) trained on explicit ratings to minimize RMSE. Recommendations
are the items with the highest predicted rating, excluding items the
user has already rated. **Limitation:** SVD has no notion of *when* a
rating happened — a user's 5-star rating from three years ago counts
identically to one from yesterday, and the *order* of interactions
carries no signal at all.

### 3.2 Sequential model: GRU next-item prediction

Recommendation is reframed as **next-item prediction**: given a
left-padded sequence of a user's past item indices (most recent items
at the end, so the final hidden state is recency-weighted), predict a
distribution over all items and recommend the top-k.

```
Embedding(num_items+1, embed_dim, padding_idx=0)
  → GRU(embed_dim → hidden_dim, num_layers=1)
  → Dropout
  → Linear(hidden_dim → num_items+1)
```

- Item index 0 is reserved for padding; loss uses
  `CrossEntropyLoss(ignore_index=0)`.
- Training pairs use a **sliding window** over each user's train
  sequence (`input = items[:t]`, `target = items[t]`) rather than one
  example per user — this gives ~97k training pairs from 943 users
  instead of 943, which matters on a dataset this small.
- Sequences are truncated/left-padded to `max_seq_len=50`.
- An optional lightweight **additive attention** layer over GRU
  per-timestep outputs is implemented and gated behind
  `config.gru.use_attention` (default `false`) — see Section 8.

### 3.3 Evaluation protocol: leave-one-out

For every eligible user, sorted by timestamp:

- **Test** = the last item.
- **Validation** = the second-to-last item.
- **Train** = everything before that (+ sliding-window pairs from it).

At test time the model sees train + validation item as context (the
validation item was used only for model selection, not as a training
target) and must rank the true next item as high as possible among all
items the user hasn't seen.

SVD is trained on the identical information cutoff (same held-out
val/test rows excluded) but — realistically — is not restricted to
users with a minimum sequence length, since collaborative filtering
doesn't need one. Both models are scored by the **same harness on the
same held-out test items for the same eligible users**, so the
comparison is fair.

### 3.4 Evaluation harness (`src/eval/metrics.py`)

Pure NumPy/stdlib, framework-free (no `torch` import) so it's trivially
unit-tested in isolation (`tests/test_metrics.py`, 31 tests, all
hand-computed toy cases): `precision@k`, `recall@k`, `hit_rate@k`,
`ndcg@k`, `mrr`, aggregated by `evaluate_model()`.

**Honesty note:** under leave-one-out there is exactly **one** held-out
relevant item per user, so mathematically `recall@k == hit_rate@k` and
`precision@k == hit_rate@k / k` for the sequential task — that's not a
bug, it's a property of the single-item held-out design. **HR@k,
NDCG@k, and MRR are the meaningful headline metrics here**;
precision/recall are reported mainly for completeness and because
they're the natural framing for SVD's top-N task.

## 4. Results

All models evaluated on the same 943 held-out test items via
`src/compare.py` → [`artifacts/results.json`](artifacts/results.json).

| Metric | SVD | Popularity | **GRU** |
|---|---|---|---|
| Precision@5 | 0.0025 | 0.0102 | **0.0204** |
| Precision@10 | 0.0024 | 0.0077 | **0.0162** |
| Precision@20 | 0.0024 | 0.0059 | **0.0124** |
| Recall@5 / HR@5 | 0.0127 | 0.0509 | **0.1018** |
| Recall@10 / HR@10 | 0.0244 | 0.0774 | **0.1622** |
| Recall@20 / HR@20 | 0.0477 | 0.1177 | **0.2471** |
| NDCG@5 | 0.0075 | 0.0285 | **0.0672** |
| NDCG@10 | 0.0110 | 0.0370 | **0.0866** |
| NDCG@20 | 0.0169 | 0.0471 | **0.1082** |
| **MRR** | 0.0087 | 0.0275 | **0.0697** |

![Metric comparison](plots/metric_comparison.png)
![Loss curve](plots/loss_curve.png)

**The GRU wins on every ranking metric at every k** — NDCG@10 improves
7.9× over SVD (0.087 vs. 0.011) and 2.3× over a plain popularity
baseline (0.037). Training converged in 14 epochs (early-stopped from a
budget of 30, patience 5) on validation NDCG@10.

## 5. Honest analysis

**The most interesting finding isn't that GRU beat SVD — it's that SVD
lost to a trivial popularity baseline.** This is a well-documented
effect in the recommender-systems literature (Cremonesi et al., 2010,
*"Performance of Recommender Algorithms on Top-N Recommendation
Tasks"*): a model trained to minimize **rating-prediction RMSE** is not
directly optimizing for **top-N ranking**. Inspecting SVD's top
recommendations confirms this concretely — for a sample user, SVD's
top-5 picks had 44–342 ratings in the training set, versus 400–576 for
the items a plain popularity count would surface. SVD finds items it's
confident carry a high *predicted rating*, which skews toward
lower-volume items where the rating-bias terms are less anchored to the
global mean — not items a user is actually likely to interact with
next. This is exactly the mismatch the GRU avoids: it's trained with a
categorical cross-entropy loss directly over "which item comes next,"
the same objective the evaluation metrics measure.

**Where GRU wins, and why:** by construction, the GRU's last hidden
state is a recency-weighted summary of the sequence — recent items
dominate the prediction the way they dominate real viewing/browsing
behavior (finish a franchise → watch the next one; binge a genre →
next item is usually the same genre). SVD's static per-item bias/factor
representation has no mechanism to express "average affinity" shifting
because of *what the user just did*.

**Where SVD is still competitive/useful:** it needs no minimum sequence
length (useful for sparser real-world datasets where the GRU's cold-
start bucket would actually be non-empty, unlike here), it's cheap to
retrain (~2 seconds), and it directly models explicit rating magnitude
rather than only implicit next-item propensity — useful if the product
surface actually shows predicted star ratings rather than a ranked
feed.

## 6. Cold-start handling

`src/models/popularity.py` implements `PopularityRecommender`: ranks
items by raw interaction count in the (leakage-safe) training split.
`src/recommend.py`'s `RecommenderService.is_cold_start(user_id)`
implements the routing rule used by both the API and the Streamlit app:

> If a user is **unrecognized** (not seen during training) **or** below
> `min_interactions_per_user` (config, default 5), serve
> `PopularityRecommender` regardless of the requested model. Otherwise
> serve the requested model (SVD or GRU).

As noted in Section 2, ml-100k's built-in ≥20-ratings-per-user floor
means the low-interaction branch of this rule is never triggered on
this dataset — but the unrecognized-user branch is, and is exactly the
cold-start case a real deployment needs (a brand-new signup with zero
history can't be scored by either sequential or matrix-factorization
models, only by whatever's aggregately popular).

## 7. Serving

### FastAPI (`app/api.py`)

All artifacts (GRU weights, id maps, item metadata, popularity counts)
load **once at startup** via a lifespan handler, not per request.

```
GET /health
GET /recommend/{user_id}?k=10&model=gru      # model ∈ {gru, svd, popularity}
GET /compare/{user_id}?k=10                  # SVD and GRU side by side
```

Run locally:

```bash
uvicorn app.api:app --host 0.0.0.0 --port 8000
# then, e.g.:
curl "http://localhost:8000/recommend/1?k=5&model=gru"
curl "http://localhost:8000/compare/1?k=5"
```

Example response:

```json
{
  "user_id": 1,
  "model": "gru",
  "cold_start": false,
  "recommendations": [
    {"item_id": 739, "title": "Pretty Woman (1990)", "score": 2.47},
    {"item_id": 318, "title": "Schindler's List (1993)", "score": 2.45}
  ]
}
```

Unknown user ids are handled gracefully via the cold-start rule
(`cold_start: true`, `model: "popularity"` in the response) rather than
erroring.

### Streamlit (`app/streamlit_app.py`)

A single-page demo: pick a `user_id`, `k`, and model in the sidebar;
see the user's recent interaction history alongside top-k
recommendations, plus a **GRU-vs-SVD side-by-side toggle** for live
demos. Imports `src/recommend.py` directly (documented choice — no need
to spin up the API separately for a local demo; swapping to HTTP calls
against `app/api.py` is a drop-in change since the response shape is
identical).

```bash
streamlit run app/streamlit_app.py
```

### Docker

```bash
docker compose up --build
```

- API: [http://localhost:8000/docs](http://localhost:8000/docs) (interactive Swagger UI)
- Streamlit: [http://localhost:8501](http://localhost:8501)

The image copies only source code and `artifacts/` — not `data/raw` or
`data/processed` — so serving is fully decoupled from the training
pipeline. `src/recommend.py` reads everything it needs from a single
self-contained `artifacts/serving_bundle.pkl` (item titles, popularity
counts, per-user history, SVD training split) built once by
`python -m src.data.preprocess`.

## 8. Optional stretch: lightweight attention

`src/models/gru_model.py` includes an `AdditiveAttention` module — a
single learned weighting over GRU per-timestep outputs, feeding an
attention-weighted context vector to the output layer instead of only
the last hidden state. This is **not** a transformer (no self-attention,
no multi-head, no positional encoding stack) — it's one attention
mechanism, included to speak concretely to attention conceptually.
Gated behind `config.gru.use_attention` (default `false`); the shipped
results above use the plain last-hidden-state GRU.

## 9. How to reproduce

```bash
# 1. Environment
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data
python -m src.data.download        # fetches ml-100k into data/raw/
python -m src.data.eda             # prints summary stats, saves histogram
python -m src.data.preprocess      # builds sequences/splits + serving bundle

# 3. Train
python -m src.models.train_gru     # trains GRU, saves artifacts/gru_model.pt + loss_curve.png

# 4. Evaluate (both models, writes artifacts/results.json + metric_comparison.png)
python -m src.compare

# 5. Serve
uvicorn app.api:app --reload
streamlit run app/streamlit_app.py

# Tests
pytest
```

## 10. Repository structure

```
recsys/
├── config.yaml              # all hyperparameters
├── src/
│   ├── config.py             # typed config loader + seed-everything
│   ├── data/                 # download, load, EDA, preprocessing
│   ├── eval/metrics.py       # precision/recall/ndcg/hr/mrr (framework-free)
│   ├── models/
│   │   ├── baseline_svd.py   # SVD baseline
│   │   ├── gru_model.py      # GRU + optional attention
│   │   ├── train_gru.py      # training loop, early stopping
│   │   └── popularity.py     # cold-start fallback
│   ├── recommend.py          # unified recommend(user_id, k, model) + cold-start routing
│   └── compare.py            # runs all models through the shared harness
├── app/
│   ├── api.py                 # FastAPI service
│   └── streamlit_app.py       # Streamlit demo
├── artifacts/                 # gru_model.pt, id_maps.pkl, serving_bundle.pkl (gitignored), results.json (committed)
├── plots/                      # committed as evidence
├── tests/test_metrics.py       # 31 unit tests on the eval harness
├── Dockerfile / docker-compose.yml
```

## 11. Future work

- Extend the sequential model with self-attention (SASRec-style) to
  capture longer-range dependencies than a single-layer GRU's hidden
  state can carry.
- Try an implicit-feedback ALS baseline alongside SVD — since Section 5
  shows explicit-rating RMSE optimization is a poor proxy for top-N
  ranking, a ranking-aware classical baseline (implicit ALS / BPR)
  would be a fairer classical comparison point than rating-based SVD.
- Add lightweight experiment tracking (e.g., a local MLflow instance)
  once there's more than one architecture variant to compare beyond the
  attention on/off toggle.
