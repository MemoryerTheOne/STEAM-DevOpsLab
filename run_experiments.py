import argparse
from functools import lru_cache
import csv
import os
import time
import torch
import torch.utils.data as Data

from dataLoader import TestDataset
from model import model as SteamModel
from rollback import build_cooccurrence_graph, build_item_popularity, iterative_correct
from script import (
    aggregate_seed_metrics,
    evaluate_by_popularity_buckets,
    evaluate_full_ranking,
    evaluate_function,
    get_metrics,
    init_seeds,
    seqs_normalization_test,
)


DATASET_DEFAULTS = {
    'Beauty': {
        'item_num': 12104,
        'train': './Beauty/train.dat',
        'test': './Beauty/test.dat',
        'test_noisy': './Beauty/noisy_all_0.8_0.1_0.1_test.dat',
        'test_neg': './Beauty/test_neg.dat',
    },
    'Sports': {
        'item_num': 18360,
        'train': './Sports/train.dat',
        'test': './Sports/test.dat',
        'test_noisy': './Sports/noisy_all_0.8_0.1_0.1_test.dat',
        'test_neg': './Sports/test_neg.dat',
    },
    'Yelp': {
        'item_num': 16555,
        'train': './Yelp/train.dat',
        'test': './Yelp/test.dat',
        'test_noisy': './Yelp/noisy_all_0.8_0.1_0.1_test.dat',
        'test_neg': './Yelp/test_neg.dat',
    },
}


@lru_cache(maxsize=2)
def evaluation_data(test_file, test_neg_file, item_num, modified_max_seqs_len, max_users):
    # Reuse the original and noisy splits across seeds and ablations.
    dataset = TestDataset(test_file, test_neg_file, item_num, modified_max_seqs_len)
    if max_users is not None:
        dataset.test_data = [s[-modified_max_seqs_len:] for s in dataset.test_data[:max_users]]
        dataset.test_neg_data = dataset.test_neg_data[:max_users]
    return dataset


def resolve_ckpt(save_path, epoch):
    p1 = os.path.join(save_path, 'model', f'steam-{epoch}.pth')
    if os.path.exists(p1):
        return p1
    p2 = os.path.join(save_path, f'steam-{epoch}.pth')
    if os.path.exists(p2):
        return p2
    raise FileNotFoundError(f'Checkpoint not found at {p1} or {p2}')


def run_single_eval(
    net,
    test_file,
    test_neg_file,
    item_num,
    batch_size,
    modified_max_seqs_len,
    max_insert_num,
    rounds=1,
    rollback=False,
    rollback_margin=0.0,
    rollback_level='seq',
    pop_aware=False,
    pop_stats=None,
    graph_check=False,
    cooc_graph=None,
    full_ranking=False,
    log_buckets=False,
    max_users=None,
    seed=0,
):
    init_seeds(seed)
    device = next(net.parameters()).device
    dataset = evaluation_data(test_file, test_neg_file, item_num, modified_max_seqs_len, max_users)
    dataloader = Data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    use_multiround = (rounds > 1 or rollback or pop_aware or graph_check)
    total_mod = []
    total_full_mod = []
    all_targets = []
    round_stats_agg = {}
    t0 = time.time()

    with torch.no_grad():
        for batch in dataloader:
            _, test_neg, _, leave_one_seq, target = batch
            test_neg = test_neg.to(device)
            leave_one_seq = leave_one_seq.to(device)
            target = target.to(device)
            all_targets.extend(target.tolist())

            if not use_multiround:
                t_r = time.time()
                dec, ins = net.corrector_inference(leave_one_seq)
                mod_seqs = net.seqs_correction(dec, ins, leave_one_seq)
                r_time = time.time() - t_r
                num_changed = sum(
                    1 for a, b in zip(leave_one_seq.tolist(), mod_seqs)
                    if [x for x in a if x != 0] != b
                )
                rs_list = [{
                    'round': 1, 'num_seqs': len(mod_seqs), 'num_changed': num_changed,
                    'edits_proposed': 0, 'edits_accepted': 0, 'edits_rolled_back': 0,
                    'runtime_sec': r_time,
                }]
            else:
                mod_seqs, rs_list = iterative_correct(
                    model=net,
                    leave_one_seq=leave_one_seq,
                    item_num=item_num,
                    modified_max_seqs_len=modified_max_seqs_len,
                    max_insert_num=max_insert_num,
                    rounds=rounds,
                    use_rollback=rollback,
                    rollback_margin=rollback_margin,
                    rollback_level=rollback_level,
                    pop_aware=pop_aware,
                    pop_stats=pop_stats,
                    graph_check=graph_check,
                    cooc_graph=cooc_graph,
                )

            for rs in rs_list:
                r = rs['round']
                if r not in round_stats_agg:
                    round_stats_agg[r] = {
                        'round': r, 'num_seqs': 0, 'num_changed': 0,
                        'edits_proposed': 0, 'edits_accepted': 0,
                        'edits_rolled_back': 0, 'runtime_sec': 0.0,
                    }
                agg = round_stats_agg[r]
                agg['num_seqs'] += rs['num_seqs']
                agg['num_changed'] += rs['num_changed']
                agg['edits_proposed'] += rs.get('edits_proposed', 0)
                agg['edits_accepted'] += rs.get('edits_accepted', 0)
                agg['edits_rolled_back'] += rs.get('edits_rolled_back', 0)
                agg['runtime_sec'] += rs['runtime_sec']

            mod_masked = seqs_normalization_test(mod_seqs, modified_max_seqs_len, item_num).to(device)
            logits = net.forward(mod_masked)
            logits = logits[mod_masked == item_num - 1]
            total_mod.extend(evaluate_function(logits, target, test_neg))
            if full_ranking:
                total_full_mod.extend(evaluate_full_ranking(logits, target, item_num))

    elapsed = time.time() - t0
    sampled = {
        'hr@5': get_metrics('recall@5', total_mod),
        'hr@10': get_metrics('recall@10', total_mod),
        'mrr@5': get_metrics('mrr@5', total_mod),
        'mrr@10': get_metrics('mrr@10', total_mod),
    }
    full = None
    if full_ranking:
        full = {
            'hr@5': get_metrics('recall@5', total_full_mod),
            'hr@10': get_metrics('recall@10', total_full_mod),
            'mrr@5': get_metrics('mrr@5', total_full_mod),
            'mrr@10': get_metrics('mrr@10', total_full_mod),
        }
    buckets = None
    if log_buckets and pop_stats is not None:
        buckets = evaluate_by_popularity_buckets(total_mod, all_targets, pop_stats['item_bucket'])

    return {
        'sampled': sampled,
        'full': full,
        'buckets': buckets,
        'round_stats': round_stats_agg,
        'total_runtime_sec': elapsed,
    }


def fmt_ms(agg):
    if agg.get('p_value') is not None:
        return f"{agg['mean']:.4f} ± {agg['std']:.4f} (p={agg['p_value']:.3g})"
    return f"{agg['mean']:.4f} ± {agg['std']:.4f} (t={agg.get('t_stat', 0.0):.2f})"


def main():
    parser = argparse.ArgumentParser(description='Run STEAM multi-round experiments and generate EMPIRICAL_REPORT.md')
    parser.add_argument('--dataset', type=str, default='Beauty', choices=['Beauty', 'Sports', 'Yelp'])
    parser.add_argument('--ckpt_dir', type=str, default='./save_smoke/')
    parser.add_argument('--epoch', type=int, default=1)
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    parser.add_argument('--lite', action='store_true', default=False)
    parser.add_argument('--lite_users', type=int, default=200)
    parser.add_argument('--full_ranking', action='store_true', default=False)
    parser.add_argument('--out_csv', type=str, default='experiments_results.csv')
    parser.add_argument('--out_md', type=str, default='EMPIRICAL_REPORT.md')
    args = parser.parse_args()

    cfg = DATASET_DEFAULTS[args.dataset]
    item_num = cfg['item_num']
    batch_size = 32 if args.lite else 256
    hidden_unit = 32 if args.lite else 64
    modified_max_seqs_len = 25 if args.lite else 60
    max_insert_num = 3 if args.lite else 5
    max_users = args.lite_users if args.lite else None

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = resolve_ckpt(args.ckpt_dir, args.epoch)
    net = SteamModel(0.5, hidden_unit, item_num, 1, 1, max_insert_num).to(device)
    net.load_state_dict(torch.load(ckpt_path, map_location=device))
    net.eval()

    pop_stats = build_item_popularity(cfg['train'], item_num, num_buckets=5)
    cooc_graph = build_cooccurrence_graph(cfg['train'], item_num)

    # 1 & 2. Ablation Matrix (also covers baseline vs full method)
    ablations = [
        ('STEAM Baseline (R=1)', dict(rounds=1, rollback=False, rollback_level='seq', pop_aware=False, graph_check=False)),
        ('Multi-Round Unverified (R=3)', dict(rounds=3, rollback=False, rollback_level='seq', pop_aware=False, graph_check=False)),
        ('Seq-Level PLL Rollback (R=3)', dict(rounds=3, rollback=True, rollback_level='seq', pop_aware=False, graph_check=False)),
        ('Edit-Level PLL Rollback (R=3)', dict(rounds=3, rollback=True, rollback_level='edit', pop_aware=False, graph_check=False)),
        ('+ Pop-Aware (R=3, seq)', dict(rounds=3, rollback=True, rollback_level='seq', pop_aware=True, graph_check=False)),
        ('+ Graph Check (R=3, seq)', dict(rounds=3, rollback=True, rollback_level='seq', pop_aware=False, graph_check=True)),
        ('Full Method (R=3, edit+pop+graph)', dict(rounds=3, rollback=True, rollback_level='edit', pop_aware=True, graph_check=True)),
    ]

    csv_rows = []
    ablation_real = {}
    ablation_noisy = {}
    diagnostics_by_name = {}

    for name, opts in ablations:
        real_runs = []
        noisy_runs = []
        for s in args.seeds:
            res_r = run_single_eval(
                net, cfg['test'], cfg['test_neg'], item_num, batch_size,
                modified_max_seqs_len, max_insert_num,
                pop_stats=pop_stats, cooc_graph=cooc_graph,
                full_ranking=args.full_ranking, log_buckets=True,
                max_users=max_users, seed=s, **opts,
            )
            res_n = run_single_eval(
                net, cfg['test_noisy'], cfg['test_neg'], item_num, batch_size,
                modified_max_seqs_len, max_insert_num,
                pop_stats=pop_stats, cooc_graph=cooc_graph,
                full_ranking=args.full_ranking, log_buckets=False,
                max_users=max_users, seed=s, **opts,
            )
            real_runs.append(res_r)
            noisy_runs.append(res_n)
            csv_rows.append({
                'suite': 'ablation', 'dataset': args.dataset, 'variant': name,
                'split': 'real', 'seed': s, **res_r['sampled'],
                'runtime_sec': round(res_r['total_runtime_sec'], 3),
            })
            csv_rows.append({
                'suite': 'ablation', 'dataset': args.dataset, 'variant': name,
                'split': 'noisy', 'seed': s, **res_n['sampled'],
                'runtime_sec': round(res_n['total_runtime_sec'], 3),
            })
        ablation_real[name] = real_runs
        ablation_noisy[name] = noisy_runs
        diagnostics_by_name[name] = real_runs[0]

    # 4. Margin & Round sensitivity (seed[0])
    margin_sweep = []
    for delta in [-0.1, 0.0, 0.05, 0.1]:
        res = run_single_eval(
            net, cfg['test'], cfg['test_neg'], item_num, batch_size,
            modified_max_seqs_len, max_insert_num,
            rounds=3, rollback=True, rollback_margin=delta, rollback_level='seq',
            pop_stats=pop_stats, cooc_graph=cooc_graph,
            max_users=max_users, seed=args.seeds[0],
        )
        margin_sweep.append((delta, res))
        csv_rows.append({
            'suite': 'margin_sweep', 'dataset': args.dataset, 'variant': f'delta={delta}',
            'split': 'real', 'seed': args.seeds[0], **res['sampled'],
            'runtime_sec': round(res['total_runtime_sec'], 3),
        })

    round_sweep = []
    for r_val in [1, 2, 3, 5]:
        res = run_single_eval(
            net, cfg['test'], cfg['test_neg'], item_num, batch_size,
            modified_max_seqs_len, max_insert_num,
            rounds=r_val, rollback=(r_val > 1), rollback_margin=0.0, rollback_level='seq',
            pop_stats=pop_stats, cooc_graph=cooc_graph,
            max_users=max_users, seed=args.seeds[0],
        )
        round_sweep.append((r_val, res))
        csv_rows.append({
            'suite': 'round_sweep', 'dataset': args.dataset, 'variant': f'R={r_val}',
            'split': 'real', 'seed': args.seeds[0], **res['sampled'],
            'runtime_sec': round(res['total_runtime_sec'], 3),
        })

    # Write CSV
    with open(args.out_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['suite', 'dataset', 'variant', 'split', 'seed', 'hr@5', 'hr@10', 'mrr@5', 'mrr@10', 'runtime_sec'])
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write Markdown Report
    mode_label = f'LITE CPU DEMO (`--lite`, {args.lite_users} users, epoch {args.epoch})' if args.lite else f'FULL EVALUATION (epoch {args.epoch})'
    base_real = ablation_real['STEAM Baseline (R=1)']

    lines = [
        f'# Empirical Evaluation Report — {args.dataset}',
        '',
        f'> **Execution Mode**: {mode_label} | **Checkpoint**: `{ckpt_path}` | **Device**: `{device}` | **Seeds**: `{args.seeds}`',
        '',
    ]
    if args.lite:
        lines.extend([
            '> [!WARNING]',
            f'> These numbers were generated in `--lite` CPU demo mode on an epoch-{args.epoch} checkpoint ({args.lite_users} users) to verify the full experimental pipeline end-to-end. For final paper tables, run `python run_experiments.py --dataset <Beauty|Sports|Yelp> --ckpt_dir <dir> --epoch <E> --full_ranking` on a GPU with a fully trained checkpoint.',
            '',
        ])

    lines.extend([
        '## 1. Core Benchmark & Robustness (Real vs. Simulated Noisy, 99 Sampled Negatives)',
        '',
        '| Variant | Real HR@5 | Real HR@10 | Real MRR@5 | Real MRR@10 | Noisy HR@10 | Dist(HR@10) |',
        '| :--- | :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    for name, _ in ablations:
        r_runs = ablation_real[name]
        n_runs = ablation_noisy[name]
        hr5 = aggregate_seed_metrics([x['sampled']['hr@5'] for x in r_runs], [x['sampled']['hr@5'] for x in base_real])
        hr10 = aggregate_seed_metrics([x['sampled']['hr@10'] for x in r_runs], [x['sampled']['hr@10'] for x in base_real])
        mrr5 = aggregate_seed_metrics([x['sampled']['mrr@5'] for x in r_runs], [x['sampled']['mrr@5'] for x in base_real])
        mrr10 = aggregate_seed_metrics([x['sampled']['mrr@10'] for x in r_runs], [x['sampled']['mrr@10'] for x in base_real])
        nhr10 = aggregate_seed_metrics([x['sampled']['hr@10'] for x in n_runs])
        dist = ((nhr10['mean'] - hr10['mean']) / hr10['mean']) if hr10['mean'] > 0 else 0.0
        lines.append(
            f"| {name} | {fmt_ms(hr5)} | {fmt_ms(hr10)} | {fmt_ms(mrr5)} | {fmt_ms(mrr10)} | {nhr10['mean']:.4f} ± {nhr10['std']:.4f} | {dist:+.4f} |"
        )

    if args.full_ranking:
        lines.extend([
            '',
            '### Full-Ranking Protocol (All Valid Items, Separate from Sampled Negatives)',
            '',
            '| Variant | Real HR@5 | Real HR@10 | Real MRR@5 | Real MRR@10 |',
            '| :--- | :---: | :---: | :---: | :---: |',
        ])
        for name, _ in ablations:
            r_runs = ablation_real[name]
            f_hr5 = aggregate_seed_metrics([x['full']['hr@5'] for x in r_runs])
            f_hr10 = aggregate_seed_metrics([x['full']['hr@10'] for x in r_runs])
            f_mrr5 = aggregate_seed_metrics([x['full']['mrr@5'] for x in r_runs])
            f_mrr10 = aggregate_seed_metrics([x['full']['mrr@10'] for x in r_runs])
            lines.append(
                f"| {name} | {f_hr5['mean']:.4f} | {f_hr10['mean']:.4f} | {f_mrr5['mean']:.4f} | {f_mrr10['mean']:.4f} |"
            )

    lines.extend([
        '',
        '## 2. Popularity-Bucketed Breakdown (Hot Bucket 0 → Cold Bucket 4, Seed 0)',
        '',
        '| Variant | Bucket 0 (Hot) HR@10 | Bucket 1 HR@10 | Bucket 2 HR@10 | Bucket 3 HR@10 | Bucket 4 (Cold) HR@10 |',
        '| :--- | :---: | :---: | :---: | :---: | :---: |',
    ])
    for name in ('STEAM Baseline (R=1)', '+ Pop-Aware (R=3, seq)', '+ Graph Check (R=3, seq)', 'Full Method (R=3, edit+pop+graph)'):
        b = diagnostics_by_name[name]['buckets']
        lines.append(
            f"| {name} | {b[0]['recall@10']:.4f} (n={b[0]['count']}) | {b[1]['recall@10']:.4f} (n={b[1]['count']}) | {b[2]['recall@10']:.4f} (n={b[2]['count']}) | {b[3]['recall@10']:.4f} (n={b[3]['count']}) | {b[4]['recall@10']:.4f} (n={b[4]['count']}) |"
        )

    lines.extend([
        '',
        '## 3. Per-Round Convergence & Rollback Diagnostics (Full Method, Seed 0)',
        '',
        '| Round | Sequences Changed | % Changed | Edits Proposed | Edits Accepted | Edits Rolled Back | Runtime (s) |',
        '| :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    full_rs = diagnostics_by_name['Full Method (R=3, edit+pop+graph)']['round_stats']
    for r in sorted(full_rs.keys()):
        st = full_rs[r]
        pct = 100.0 * st['num_changed'] / max(1, st['num_seqs'])
        lines.append(
            f"| {r} | {st['num_changed']}/{st['num_seqs']} | {pct:.2f}% | {st['edits_proposed']} | {st['edits_accepted']} | {st['edits_rolled_back']} | {st['runtime_sec']:.2f} |"
        )

    lines.extend([
        '',
        '## 4. Hyperparameter Sensitivity (Seed 0)',
        '',
        '### Rollback Margin (`--rollback_margin` $\\delta$, $R=3$, seq)',
        '',
        '| $\\delta$ | HR@5 | HR@10 | MRR@5 | MRR@10 | Runtime (s) |',
        '| :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    for delta, res in margin_sweep:
        s = res['sampled']
        lines.append(f"| {delta} | {s['hr@5']:.4f} | {s['hr@10']:.4f} | {s['mrr@5']:.4f} | {s['mrr@10']:.4f} | {res['total_runtime_sec']:.2f} |")

    lines.extend([
        '',
        '### Round Count ($R \\in \\{1, 2, 3, 5\\}$, $\\delta=0.0$, seq)',
        '',
        '| $R$ | HR@5 | HR@10 | MRR@5 | MRR@10 | Runtime (s) |',
        '| :---: | :---: | :---: | :---: | :---: | :---: |',
    ])
    for r_val, res in round_sweep:
        s = res['sampled']
        lines.append(f"| {r_val} | {s['hr@5']:.4f} | {s['hr@10']:.4f} | {s['mrr@5']:.4f} | {s['mrr@10']:.4f} | {res['total_runtime_sec']:.2f} |")

    with open(args.out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Wrote {args.out_csv} and {args.out_md}')


if __name__ == '__main__':
    main()
