import csv
from pathlib import Path
from statistics import mean

folder = Path(__file__).resolve().parent
with (folder.parent / 'experiments_results.csv').open() as stream:
    rows = [r for r in csv.DictReader(stream) if r['suite'] == 'ablation' and r['dataset'] == 'Beauty']
labels = {
    'STEAM Baseline (R=1)': 'One pass',
    'Multi-Round Unverified (R=3)': 'Unchecked',
    'Seq-Level PLL Rollback (R=3)': 'Sequence',
    'Edit-Level PLL Rollback (R=3)': 'Edit',
    '+ Pop-Aware (R=3, seq)': 'Popularity',
    '+ Graph Check (R=3, seq)': 'Graph',
    'Full Method (R=3, edit+pop+graph)': 'Combined',
}
lines = []
for variant, label in labels.items():
    values = []
    for split, metrics in [('real', ['hr@10', 'mrr@5', 'mrr@10']), ('noisy', ['hr@10'])]:
        subset = [r for r in rows if r['variant'] == variant and r['split'] == split]
        assert sorted(r['seed'] for r in subset) == ['0', '1', '2'], variant
        values.extend(f'{mean(float(r[m]) for r in subset):.4f}' for m in metrics)
    lines.append(' & '.join([label, *values]) + r' \\')
lines.append(r'\bottomrule')
(folder / 'results.tex').write_text('\n'.join(lines) + '\n', newline='\n')
