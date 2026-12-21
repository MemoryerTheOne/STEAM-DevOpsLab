# Empirical Evaluation Report — Beauty

> **Execution Mode**: LITE CPU DEMO (`--lite`, 200 users, epoch 1) | **Checkpoint**: `./save_smoke/model\steam-1.pth` | **Device**: `cpu` | **Seeds**: `[0, 1, 2]`

> [!WARNING]
> These numbers were generated in `--lite` CPU demo mode on an epoch-1 checkpoint (200 users) to verify the full experimental pipeline end-to-end. For final paper tables, run `python run_experiments.py --dataset <Beauty|Sports|Yelp> --ckpt_dir <dir> --epoch <E> --full_ranking` on a GPU with a fully trained checkpoint.

## 1. Core Benchmark & Robustness (Real vs. Simulated Noisy, 99 Sampled Negatives)

| Variant | Real HR@5 | Real HR@10 | Real MRR@5 | Real MRR@10 | Noisy HR@10 | Dist(HR@10) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| STEAM Baseline (R=1) | 0.1400 ± 0.0000 (t=0.00) | 0.2200 ± 0.0000 (t=0.00) | 0.0885 ± 0.0000 (t=0.00) | 0.0994 ± 0.0000 (t=0.00) | 0.2250 ± 0.0000 | +0.0227 |
| Multi-Round Unverified (R=3) | 0.1400 ± 0.0000 (t=0.00) | 0.2200 ± 0.0000 (t=0.00) | 0.0910 ± 0.0000 (t=0.00) | 0.1019 ± 0.0000 (t=0.00) | 0.2250 ± 0.0000 | +0.0227 |
| Seq-Level PLL Rollback (R=3) | 0.1400 ± 0.0000 (t=0.00) | 0.2200 ± 0.0000 (t=0.00) | 0.0910 ± 0.0000 (t=0.00) | 0.1019 ± 0.0000 (t=0.00) | 0.2250 ± 0.0000 | +0.0227 |
| Edit-Level PLL Rollback (R=3) | 0.1400 ± 0.0000 (t=0.00) | 0.2200 ± 0.0000 (t=0.00) | 0.0885 ± 0.0000 (t=0.00) | 0.0994 ± 0.0000 (t=0.00) | 0.2250 ± 0.0000 | +0.0227 |
| + Pop-Aware (R=3, seq) | 0.1400 ± 0.0000 (t=0.00) | 0.2200 ± 0.0000 (t=0.00) | 0.0885 ± 0.0000 (t=0.00) | 0.0994 ± 0.0000 (t=0.00) | 0.2250 ± 0.0000 | +0.0227 |
| + Graph Check (R=3, seq) | 0.1400 ± 0.0000 (t=0.00) | 0.2200 ± 0.0000 (t=0.00) | 0.0885 ± 0.0000 (t=0.00) | 0.0994 ± 0.0000 (t=0.00) | 0.2250 ± 0.0000 | +0.0227 |
| Full Method (R=3, edit+pop+graph) | 0.1400 ± 0.0000 (t=0.00) | 0.2200 ± 0.0000 (t=0.00) | 0.0885 ± 0.0000 (t=0.00) | 0.0994 ± 0.0000 (t=0.00) | 0.2250 ± 0.0000 | +0.0227 |

### Full-Ranking Protocol (All Valid Items, Separate from Sampled Negatives)

| Variant | Real HR@5 | Real HR@10 | Real MRR@5 | Real MRR@10 |
| :--- | :---: | :---: | :---: | :---: |
| STEAM Baseline (R=1) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Multi-Round Unverified (R=3) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Seq-Level PLL Rollback (R=3) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Edit-Level PLL Rollback (R=3) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| + Pop-Aware (R=3, seq) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| + Graph Check (R=3, seq) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Full Method (R=3, edit+pop+graph) | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

## 2. Popularity-Bucketed Breakdown (Hot Bucket 0 → Cold Bucket 4, Seed 0)

| Variant | Bucket 0 (Hot) HR@10 | Bucket 1 HR@10 | Bucket 2 HR@10 | Bucket 3 HR@10 | Bucket 4 (Cold) HR@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| STEAM Baseline (R=1) | 0.4500 (n=20) | 0.6000 (n=30) | 0.2800 (n=25) | 0.1860 (n=43) | 0.0244 (n=82) |
| + Pop-Aware (R=3, seq) | 0.4500 (n=20) | 0.6000 (n=30) | 0.2800 (n=25) | 0.1860 (n=43) | 0.0244 (n=82) |
| + Graph Check (R=3, seq) | 0.4500 (n=20) | 0.6000 (n=30) | 0.2800 (n=25) | 0.1860 (n=43) | 0.0244 (n=82) |
| Full Method (R=3, edit+pop+graph) | 0.4500 (n=20) | 0.6000 (n=30) | 0.2800 (n=25) | 0.1860 (n=43) | 0.0244 (n=82) |

## 3. Per-Round Convergence & Rollback Diagnostics (Full Method, Seed 0)

| Round | Sequences Changed | % Changed | Edits Proposed | Edits Accepted | Edits Rolled Back | Runtime (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0/200 | 0.00% | 0 | 0 | 0 | 2.02 |

## 4. Hyperparameter Sensitivity (Seed 0)

### Rollback Margin (`--rollback_margin` $\delta$, $R=3$, seq)

| $\delta$ | HR@5 | HR@10 | MRR@5 | MRR@10 | Runtime (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| -0.1 | 0.1400 | 0.2200 | 0.0910 | 0.1019 | 4.15 |
| 0.0 | 0.1400 | 0.2200 | 0.0910 | 0.1019 | 3.98 |
| 0.05 | 0.1400 | 0.2200 | 0.0885 | 0.0994 | 6.49 |
| 0.1 | 0.1400 | 0.2200 | 0.0885 | 0.0994 | 2.24 |

### Round Count ($R \in \{1, 2, 3, 5\}$, $\delta=0.0$, seq)

| $R$ | HR@5 | HR@10 | MRR@5 | MRR@10 | Runtime (s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0.1400 | 0.2200 | 0.0885 | 0.0994 | 1.05 |
| 2 | 0.1400 | 0.2200 | 0.0910 | 0.1019 | 1.96 |
| 3 | 0.1400 | 0.2200 | 0.0910 | 0.1019 | 2.37 |
| 5 | 0.1400 | 0.2200 | 0.0910 | 0.1019 | 2.40 |
