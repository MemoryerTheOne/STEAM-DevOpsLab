# A Self-Correcting Sequential Recommender

> Codes for WWW'23: A Self-Correcting Sequential Recommender

## Name and Roll No: M.Ehtisaam Ullah Khan, 232065

## Introduction

Sequential recommendations aim to capture users’ preferences from their historical interactions so as to predict the next item that they will interact with. Sequential recommendation methods usually assume that all items in a user’s historical interactions reflect her/his preference and transition patterns between items. However, real-world interaction data is imperfect in that (i) users might erroneously click on items, i.e., so-called misclicks on irrelevant items, and (ii) users might miss items, i.e., unexposed relevant items due to inaccurate recommendations.

To tackle the two issues listed above, we propose STEAM, a Self-correcTing sEquentiAl recoMmender. STEAM first corrects an input item sequence by adjusting the misclicked and/or missed items. It then uses the corrected item sequence to train a recommender and make the next item prediction. We design an item-wise corrector that can adaptively select one type of operation for each item in the sequence. The operation types are ‘keep’, ‘delete’ and ‘insert.’ In order to train the item-wise corrector without requiring additional labeling, we design two self-supervised learning mechanisms: (i) deletion correction (i.e., deleting randomly inserted items), and (ii) insertion correction (i.e., predicting randomly deleted items). We integrate the corrector with the recommender by sharing the encoder and by training them jointly.

## Requirements

To install the required packages, please run:

```python
pip install -r requirements.txt
```

## Datasets

We use [Beauty](http://jmcauley.ucsd.edu/data/amazon/links.html), [Sports_and_Outdoors ](http://jmcauley.ucsd.edu/data/amazon/links.html)and [Yelp](https://www.yelp.com/dataset) datasets for experiments. We have uploaded the processed datasets here. However, if you download raw datasets from official websites, please refer to *./dataprocessing/readme.md* for the details about dataset processing.

## Experiments

For training, validating and testing model on *Beauty* dataset, please run:

```python
python main.py -m=train
python main.py -m=valid
python main.py -m=test
```

For other datasets, please revise the path of dataset and item_num in *main.py*.

If you want to set the probabilities of keep, delete and insert for generating randomly modified sequences when training, please revise the plist in *main.py*.

If you want to get the performances on the changed sequence group and the unchanged sequence group under a certain epoch, for example, evaluate the 100th epoch, please run:

```python
python evaluate_on_mod.py -e 100
```

To run the frontend, do the following:
Run it like this:

- From the repo root:
  - `cd frontend`
  - `npm install`
  - `npm start`

That uses the `start` script in `frontend/package.json`, which runs Angular’s dev server (`ng serve`).

Then open:
- `http://localhost:4200`

If you want a production build instead:
- `cd frontend`
- `npm run build`

If `npm start` says Angular CLI is missing, run:
- `npx ng serve`

Tips:
We run on the Tesla A100, which contains 40g of video memory, so we can set the maximum batch size to 256. If there is no such large resource, you need to set a smaller batch size in *main.py*. We also upload the trained models to *./checkpoint/*.

## Iterative Multi-Round Correction & Rollback

All new behavior is gated behind flags; with default `--rounds 1` and all new flags off, execution is bit-for-bit identical to original STEAM.

### New Flags (`main.py` and `evaluate_on_mod.py`)
- `--rounds <int>` (default `1`): Number of iterative correction rounds at inference.
- `--rollback`: Enable label-free pseudo-log-likelihood (PLL) rollback check.
- `--rollback_margin <float>` (default `0.0`): Minimum PLL gain required to accept an edit.
- `--rollback_level {seq,edit}` (default `seq`): Sequence-level or per-edit-group rollback.
- `--pop_aware`: Stricter delete confidence threshold for cold items (computed from `train.dat` only).
- `--graph_check`: Train-only item-item PMI co-occurrence check for inserts and deletes.
- `--full_ranking`: Also compute full-ranking metrics (kept strictly separate from 99-sampled-negative metrics).
- `--log_buckets`: Also log metrics per 5 train popularity buckets (hot to cold).
- `--seed <int>` (default `0`): Random seed.

### Example Commands

1. **Original STEAM (Beauty, epoch 253)**:
```bash
python evaluate_on_mod.py -e 253 -o ./checkpoint/Beauty/
```

2. **Multi-round with sequence-level PLL rollback (R=3)**:
```bash
python evaluate_on_mod.py -e 253 -o ./checkpoint/Beauty/ -tf ./Beauty/train.dat --rounds 3 --rollback --rollback_margin 0.0
```

3. **Full configuration (R=3, edit-level rollback + pop_aware + graph_check + full ranking + popularity buckets)**:
```bash
python evaluate_on_mod.py -e 253 -o ./checkpoint/Beauty/ -tf ./Beauty/train.dat --rounds 3 --rollback --rollback_level edit --pop_aware --graph_check --full_ranking --log_buckets --seed 0
```

4. **Sports / Yelp dataset `item_num` values**:
- Beauty: `-n 12104`
- Sports: `-n 18360` (18357 items + padding, EOS, mask)
- Yelp: `-n 16555` (16552 items + padding, EOS, mask)

5. **Aggregate results into CSV**:
```bash
python results_table.py --result_dirs ./save_r1 ./save_r3_rb --out_csv results_summary.csv
```

6. **Run unit tests**:
```bash
python -m unittest discover -s tests -v
```

---

## Running the Complete Pipeline (Docker + GitHub Actions)

### Option A: One-Command Full Stack with Docker Compose (Recommended)
[`docker-compose.yml`](docker-compose.yml) runs the full stack (`steam-studio`: Python Core i7 `--lite` backend + Angular Studio on `:8080` and PHP Experiment Portal on `:8081`) alongside `watchtower` (which automatically pulls new images from GHCR whenever a commit to `main` builds).

```powershell
# Start everything in the background (requires Docker Desktop running)
docker compose up -d

# View logs
docker compose logs -f steam-studio

# Stop everything
docker compose down
```

Open in your browser:
- **Angular + Python Studio**: http://localhost:8080
- **PHP Experiment & Report Portal**: http://localhost:8081

---

### Option B: Build & Run Docker Image Manually
```powershell
# 1. Build the multi-stage image (Node/Angular + Python CPU PyTorch + PHP CLI)
docker build -t steam-cpu:latest .

# 2. Run the full-stack container (:8080 Angular/Python + :8081 PHP)
docker rm -f steam-studio 2>$null
docker run -d --name steam-studio -p 8080:8080 -p 8081:8081 steam-cpu:latest
```

---

### Option C: Run Backend-Only Tasks Inside Docker (Core i7 `--lite` CPU Mode)
```powershell
# Run all unit tests inside the container
docker run --rm steam-cpu:latest python -m unittest discover -s tests -v

# Train 1 epoch in Core i7 --lite mode (saves to ./save_smoke/model/steam-1.pth)
docker run --rm -v "${PWD}/save_smoke:/app/save_smoke" steam-cpu:latest python main.py -m train -e 1 -o /app/save_smoke/ --lite

# Evaluate with multi-round + PLL rollback + pop_aware + graph_check
docker run --rm -v "${PWD}/save_smoke:/app/save_smoke" steam-cpu:latest python evaluate_on_mod.py -e 1 -o /app/save_smoke/ -tf ./Beauty/train.dat --rounds 3 --rollback --pop_aware --graph_check --full_ranking --log_buckets --lite

# Run automated ablation & report generator
docker run --rm -v "${PWD}/save_smoke:/app/save_smoke" steam-cpu:latest python run_experiments.py --dataset Beauty --ckpt_dir /app/save_smoke/ --epoch 1 --seeds 0 1 2 --lite --lite_users 200 --full_ranking
```

---

## Running Services Separately (Without Docker)

### 1. Python ML Backend & API Server
```powershell
# Create & activate virtual environment (first time)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy tqdm

# Run unit tests
python -m unittest discover -s tests -v

# Start backend API + static server on port 8080
python server.py --port 8080
```

### 2. Angular Frontend (Development Server)
```powershell
cd frontend
npm install
npm start        # or: npx ng serve
```
Open http://localhost:4200 (note: for `/api/*` calls to reach `server.py`, build into `frontend_dist` or run via Docker on `:8080`).

### 3. PHP Experiment & Report Portal
```powershell
# Requires PHP 8.2+ installed locally, with server.py running on :8080
php -S 0.0.0.0:8081 -t php
```
Open http://localhost:8081 (`php/index.php` for the UI, `php/api.php?action=summary|csv|health` for JSON endpoints).

---

## Automated CI/CD Pipeline (GitHub Actions → GHCR → Docker)
- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml)**: On every push/PR to `main`, validates Python syntax + unit tests (`unittest`), lints PHP (`php -l`), builds the Angular frontend (`npm run build`), and builds + tests the Docker image.
- **[`.github/workflows/cd.yml`](.github/workflows/cd.yml)**: On every successful `CI` run on `main`, deploys the Angular app to GitHub Pages, builds and pushes `ghcr.io/memoryertheone/steam-devopslab:latest` (and `:<sha>`) to GHCR, and recreates/verifies the `steam-studio` container endpoints (`:8080/api/results`, `:8081/api.php?action=health`, `:8081/api.php?action=summary`).

---

## Repository File Map (Keep Updated When Adding New Files)

| File / Folder | Purpose |
| :--- | :--- |
| [`model.py`](model.py) | STEAM Transformer model, `corrector_inference(..., return_probs)`, and batched label-free `compute_pll` |
| [`rollback.py`](rollback.py) | Multi-round `iterative_correct`, `rollback_filter` (`seq`/`edit`), `build_item_popularity`, `build_cooccurrence_graph` |
| [`dataLoader.py`](dataLoader.py) | `TrainDataset`, `ValidDataset`, `TestDataset`, and noise simulation (`raw_data_rand_modify`) |
| [`script.py`](script.py) | Seed init, sequence normalization, 99-neg `evaluate_function`, `evaluate_full_ranking`, `evaluate_by_popularity_buckets`, `aggregate_seed_metrics` |
| [`main.py`](main.py) | Training, validation, and testing CLI (`--rounds`, `--rollback`, `--pop_aware`, `--graph_check`, `--lite`, etc.) |
| [`evaluate_on_mod.py`](evaluate_on_mod.py) | Single-epoch evaluation split by modified vs. unmodified sequences |
| [`run_experiments.py`](run_experiments.py) | Automated benchmark, 7-row ablation, bucket, and margin/round sweep runner |
| [`results_table.py`](results_table.py) | Aggregates `test_result_modified.txt` outputs into CSV |
| [`server.py`](server.py) | Python HTTP backend API (`/api/results`, `/api/run`) and Angular static file server (`:8080`) |
| [`php/index.php`](php/index.php) | Server-side PHP Experiment Portal & live inference UI (`:8081`) |
| [`php/api.php`](php/api.php) | PHP JSON API (`health`, `summary`, `csv`, and `run` proxy to Python `:8080`) |
| [`frontend/`](frontend/) | Angular 17 STEAM Recommendation Studio SPA |
| [`tests/test_multiround.py`](tests/test_multiround.py) | Unit tests for backward compatibility, length/last-item invariants, no target leakage, and train-only graph |
| [`Dockerfile`](Dockerfile) | Multi-stage image (Node 20 Angular build + Python 3.11 CPU PyTorch + PHP CLI) |
| [`entrypoint.sh`](entrypoint.sh) | Container entrypoint starting PHP (`:8081`) and Python/Angular (`:8080`) |
| [`docker-compose.yml`](docker-compose.yml) | Full-stack container orchestration with `watchtower` auto-updates from GHCR |
| [`.dockerignore`](.dockerignore) / [`.gitignore`](.gitignore) / [`.gitattributes`](.gitattributes) | Ignore rules and binary `.pth` handling |
| [`PAPER_METHODOLOGY_GUIDE.md`](PAPER_METHODOLOGY_GUIDE.md) | Mathematical formulation & methodology guide for research paper writing |
| [`EMPIRICAL_REPORT.md`](EMPIRICAL_REPORT.md) / [`experiments_results.csv`](experiments_results.csv) | Generated empirical evaluation tables and raw CSV results |
| [`NOTES.md`](NOTES.md) | Implementation assumptions and repo differences |
