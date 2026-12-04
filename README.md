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
