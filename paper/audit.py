"""Reproduce paired ranks and lag deletion sensitivity. Run from repository root."""
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model import model
from rollback import iterative_correct
from script import seqs_normalization_test, init_seeds

folder = ROOT / 'paper'
N, WIDTH, VOCAB = 200, 25, 12104


def read(name):
    with (ROOT / 'Beauty' / (name + '.dat')).open() as f:
        return [list(map(int, s.strip().split(','))) for s in f]


def save(name, data):
    with (folder / name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def score(net, histories, targets, negatives):
    x = seqs_normalization_test(histories, WIDTH, VOCAB)
    logits = net(x)[x == VOCAB - 1]
    pos = logits.gather(1, targets[:, None])
    ranks = 1 + (logits.gather(1, negatives) >= pos).sum(1)
    return ranks.tolist(), logits.log_softmax(1).gather(1, targets[:, None]).flatten().tolist()


@torch.no_grad()
def run():
    init_seeds(0)
    torch.set_num_threads(2)
    net = model(0.5, 32, VOCAB, 1, 1, 3)
    net.load_state_dict(torch.load(ROOT / 'save_smoke/model/steam-1.pth',
                                   map_location='cpu', weights_only=True))
    net.eval()
    original = read('test')
    noisy = read('noisy_all_0.8_0.1_0.1_test')
    negatives = read('test_neg')[:N]
    print('rows, events, unique items', len(original), sum(map(len, original)),
          len({x for s in original for x in s}))
    for seqs in [original, original[:N], noisy[:N]]:
        print('length mean/median/max, truncated', mean(map(len, seqs)),
              median(map(len, seqs)), max(map(len, seqs)), sum(len(s)>WIDTH for s in seqs))
    assert all(len(set(n)) == len(n) == 99 and s[-1] not in n
               for s, n in zip(original[:N], negatives))
    assert all(x[-1] == y[-1] for x, y in zip(original[:N], noisy[:N]))
    print('altered prefixes', sum(x[-WIDTH:] != y[-WIDTH:] for x,y in zip(original[:N], noisy[:N])))
    records, effects, traces = [], {}, []
    for split, rows in [('real', original), ('noisy', noisy)]:
        counts = Counter()
        for start in range(0, N, 32):
            sample = rows[start:min(start+32, N)]
            xs = [s[-WIDTH:-1] for s in sample]
            x = torch.tensor([s+[0]*(WIDTH-len(s)) for s in xs])
            targets = torch.tensor([s[-1] for s in sample])
            neg = torch.tensor(negatives[start:start+len(xs)])
            versions = {'raw':xs, 'baseline':net.seqs_correction(*net.corrector_inference(x), x)}
            for label, rounds, verify in [('one',1,False),('unchecked',3,False),('sequence',3,True)]:
                versions[label], stats = iterative_correct(net,x,VOCAB,WIDTH,3,rounds,verify)
                for row in stats:
                    for k in ['num_changed','edits_proposed','edits_accepted','edits_rolled_back']:
                        counts[(label,row['round'],k)] += row[k]
            scores = {k:score(net,v,targets,neg) for k,v in versions.items()}
            for i in range(len(xs)):
                record = dict(split=split, row=start+i+1)
                record.update({k:v[0][i] for k,v in scores.items()})
                records.append(record)
            if split == 'real':
                histories = versions['sequence']
                for lag in range(1, 13):
                    ids = [i for i,s in enumerate(histories) if len(s)>=12]
                    changed = [list(s) for i,s in enumerate(histories) if i in ids]
                    for s in changed:
                        del s[-lag]
                    _, values = score(net,changed,targets[ids],neg[ids])
                    effects.setdefault(lag,[]).extend(abs(scores['sequence'][1][i]-v)
                                                     for i,v in zip(ids,values))
        for label, r in sorted({(k[0], k[1]) for k in counts}):
            traces.append(dict(split=split, policy=label, round=r, **{
                k: counts[label,r,k] for k in ['num_changed','edits_proposed',
                                               'edits_accepted','edits_rolled_back']}))
        subset = records[-N:]
        for key in versions:
            print(key, sum(r[key]<=10 for r in subset),mean(1/r[key] if r[key]<=10 else 0 for r in subset),
                  'vs baseline', sum(r[key]<r['baseline'] for r in subset),
                  sum(r[key]>r['baseline'] for r in subset))
        print('rank changes', [r for r in subset if len({r[k] for k in versions})>1][:12])
    save('paired.csv', records)
    save('traces.csv', traces)
    save('positions.csv',[dict(lag=k, support=len(v), mean_abs_change=f'{mean(v):.7f}')
                          for k,v in sorted(effects.items())])


if __name__ == '__main__':
    run()
