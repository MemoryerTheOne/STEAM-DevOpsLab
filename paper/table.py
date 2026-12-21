"""Validate the Beauty results and regenerate the five results tables."""
import csv
from pathlib import Path
from statistics import mean

folder = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


data = read(folder.parent / 'experiments_results.csv')
pairs = read(folder / 'paired.csv')
traces = read(folder / 'traces.csv')
positions = read(folder / 'positions.csv')
assert len(data) == 50 and all(r['dataset'] == 'Beauty' for r in data)
metrics = ['hr@5', 'hr@10', 'mrr@5', 'mrr@10']
labels = {
    'STEAM Baseline (R=1)': 'Single-pass STEAM',
    'Multi-Round Unverified (R=3)': 'Unchecked iteration',
    'Seq-Level PLL Rollback (R=3)': 'Sequence rollback',
    'Edit-Level PLL Rollback (R=3)': 'Edit rollback',
    '+ Pop-Aware (R=3, seq)': 'Sequence + popularity',
    '+ Graph Check (R=3, seq)': 'Sequence + graph',
    'Full Method (R=3, edit+pop+graph)': 'Edit + both checks',
}
lines = []


def table(key, title, columns, header, rows, wide=False):
    env = 'table*' if wide else 'table'
    lines.extend([r'\begin{' + env + '}[t]', r'\centering\footnotesize',
                  r'\caption{' + title + '}', r'\label{tab:' + key + '}',
                  r'\begin{tabular}{@{}' + columns + '@{}}', r'\toprule',
                  header + r' \\', r'\midrule'])
    lines.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{' + env + '}'])


result = []
for index, (variant, label) in enumerate(labels.items()):
    line = [label]
    for split in ['real', 'noisy']:
        runs = [r for r in data if r['suite'] == 'ablation' and
                r['variant'] == variant and r['split'] == split]
        assert sorted(r['seed'] for r in runs) == ['0', '1', '2']
        assert len({tuple(r[m] for m in metrics) for r in runs}) == 1
        if index < 3:
            key = ['baseline', 'unchecked', 'sequence'][index]
            sample = [p for p in pairs if p['split'] == split]
            assert [int(p['row']) for p in sample] == list(range(1,201))
            ranks = [int(p[key]) for p in sample]
            for m in metrics:
                k = int(m.split('@')[1])
                score = mean((1/q if m.startswith('mrr') else 1) if q <= k else 0 for q in ranks)
                assert abs(score - float(runs[0][m])) < 1e-9, (key, m, split)
        line.extend(f'{float(runs[0][m]):.4f}' for m in metrics)
    result.append(line)
table('main', 'Beauty ablations on 200 paired histories. The three evaluation seeds agree at full recorded precision. All iterative policies use a budget of three rounds.', 'lrrrrrrrr',
      r'& \multicolumn{4}{c}{Original} & \multicolumn{4}{c}{Corrupted} \\'
      r'\cmidrule(lr){2-5}\cmidrule(l){6-9} Policy & HR@5 & HR@10 & MRR@5 & MRR@10 & HR@5 & HR@10 & MRR@5 & MRR@10',result,True)

trace = []
for split in ['real','noisy']:
    rows = [r for r in traces if r['policy']=='sequence' and r['split']==split]
    assert [r['round'] for r in rows] == ['1','2','3']
    for r in rows:
        assert int(r['edits_proposed']) == int(r['edits_accepted']) + int(r['edits_rolled_back'])
        trace.append(['Original' if split=='real' else 'Corrupted',r['round'],
                      r['num_changed'],r['edits_proposed'],r['edits_accepted'],r['edits_rolled_back']])
table('trace','Sequence rollback at zero margin, seed zero. Changed counts histories. The final three columns count operations.', 'lrrrrr',
      'Split & Round & Changed & Proposed & Kept & Rejected',trace)
sweep = []
for suite, names in [('margin_sweep',['delta=-0.1','delta=0.0','delta=0.05','delta=0.1']),
                     ('round_sweep',['R=1','R=2','R=3','R=5'])]:
    for name in names:
        r, = [r for r in data if r['suite']==suite and r['variant']==name]
        assert r['seed']=='0' and r['split']=='real'
        sweep.append(['$'+name.replace('delta',r'\delta')+'$']+
                     [f'{float(r[m]):.4f}' for m in metrics]+[f"{float(r['runtime_sec']):.2f}"])
table('sweep','Original histories, seed zero. Margin sweep at three rounds and budget sweep at zero margin. Time is per recorded evaluation in seconds.', 'lrrrrr',
      'Setting & HR@5 & HR@10 & MRR@5 & MRR@10 & Time',sweep)
assert len(positions)==12 and {int(r['lag']) for r in positions} == set(range(1,13))
assert all(int(r['support'])==56 for r in positions)
ordered = sorted(positions,key=lambda r:-float(r['mean_abs_change']))
table('features','Ten most sensitive input positions among twelve tested on the same 56 histories. Lag one denotes the most recent item.', 'rrr',
      r'Rank & Lag from end & Mean absolute change (nats)',
      [[i,r['lag'],r['mean_abs_change']] for i,r in enumerate(ordered[:10],1)])
report = (folder.parent / 'EMPIRICAL_REPORT.md').read_text(encoding='utf-8')
buckets = []
for line in report.splitlines():
    if '(n=' in line:
        values = [v.strip().split(' (n=') for v in line.split('|')[2:-1]]
        buckets.append([(int(n.rstrip(')')),float(rate)) for rate,n in values])
assert len(buckets)==4 and all(b==buckets[0] for b in buckets)
assert sum(n for n,_ in buckets[0])==200
assert sum(round(n*p) for n,p in buckets[0])==44
table('buckets','Original HR@10 by target popularity at seed zero. The baseline, popularity, graph and combined policies agree in every bucket.', 'lrrrrr',
      'Bucket & 0 (hot) & 1 & 2 & 3 & 4 (cold)',
      [['Histories']+[n for n,p in buckets[0]],['Hits']+[round(n*p) for n,p in buckets[0]],
       ['HR@10']+[f'{p:.4f}' for n,p in buckets[0]]])
(folder / 'results.tex').write_text('\n'.join(lines)+'\n',newline='\n')
