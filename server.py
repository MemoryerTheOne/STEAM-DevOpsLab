import argparse
import csv
import json
import os
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

import torch

from model import model as SteamModel
from rollback import build_cooccurrence_graph, build_item_popularity, iterative_correct
from script import init_seeds, seqs_normalization_test

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'frontend_dist')
RESULTS_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiments_results.csv')

DATASET_CFG = {
    'Beauty': {
        'item_num': 12104,
        'train': './Beauty/train.dat',
        'test': './Beauty/test.dat',
        'ckpt': './save_smoke/model/steam-1.pth',
    },
}

_CACHE = {}


def load_csv_results():
    rows = []
    if not os.path.exists(RESULTS_CSV):
        return rows
    with open(RESULTS_CSV, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


def summarize_results(rows):
    ablation = [r for r in rows if r.get('suite') == 'ablation' and r.get('split') == 'real']
    by_variant = {}
    for r in ablation:
        v = r['variant']
        by_variant.setdefault(v, []).append(r)

    summary = []
    for v, items in by_variant.items():
        n = len(items)
        summary.append({
            'variant': v,
            'hr5': sum(float(x['hr@5']) for x in items) / n,
            'hr10': sum(float(x['hr@10']) for x in items) / n,
            'mrr5': sum(float(x['mrr@5']) for x in items) / n,
            'mrr10': sum(float(x['mrr@10']) for x in items) / n,
            'runtime_sec': sum(float(x['runtime_sec']) for x in items) / n,
        })
    return summary


def get_lite_resources(dataset_name):
    if dataset_name in _CACHE:
        return _CACHE[dataset_name]

    cfg = DATASET_CFG[dataset_name]
    item_num = cfg['item_num']
    pop_stats = build_item_popularity(cfg['train'], item_num, num_buckets=5)
    cooc_graph = build_cooccurrence_graph(cfg['train'], item_num)

    net = SteamModel(0.5, 32, item_num, 1, 1, 3)
    net.load_state_dict(torch.load(cfg['ckpt'], map_location='cpu', weights_only=True))
    ckpt_loaded = True
    net.eval()

    sample_seqs = []
    with open(cfg['test'], 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            seq = [int(x) for x in line.strip().split(',') if x]
            if len(seq) > 2:
                sample_seqs.append(seq[-25:])

    res = {
        'net': net,
        'item_num': item_num,
        'pop_stats': pop_stats,
        'cooc_graph': cooc_graph,
        'sample_seqs': sample_seqs,
        'ckpt_loaded': ckpt_loaded,
    }
    _CACHE[dataset_name] = res
    return res


def run_lite_correction(payload):
    dataset = payload.get('dataset', 'Beauty')
    rounds = int(payload.get('rounds', 3))
    use_rollback = bool(payload.get('rollback', True))
    rollback_level = payload.get('rollback_level', 'seq')
    pop_aware = bool(payload.get('pop_aware', True))
    graph_check = bool(payload.get('graph_check', True))
    seq_idx = int(payload.get('seq_idx', 0)) % 10

    init_seeds(0)
    res = get_lite_resources(dataset)
    net = res['net']
    item_num = res['item_num']
    raw_full = res['sample_seqs'][seq_idx]
    leave_one = raw_full[:-1]
    target_item = raw_full[-1]

    seq_tensor = torch.zeros((1, 25), dtype=torch.long)
    trimmed = leave_one[-24:]
    seq_tensor[0, :len(trimmed)] = torch.tensor(trimmed, dtype=torch.long)

    t0 = time.time()
    with torch.no_grad():
        dec0, ins0 = net.corrector_inference(seq_tensor, return_probs=False)
        dec_list = dec0[0][:len(trimmed)].tolist()
        if rounds == 1 and not use_rollback and not pop_aware and not graph_check:
            corrected = net.seqs_correction(dec0, ins0, seq_tensor)[0]
            round_stats = [{
                'round': 1, 'num_seqs': 1,
                'num_changed': int(corrected != trimmed),
                'pct_changed': 100.0 if corrected != trimmed else 0.0,
                'edits_proposed': sum(1 for d in dec_list if d != 0),
                'edits_accepted': sum(1 for d in dec_list if d != 0),
                'edits_rolled_back': 0,
                'runtime_sec': time.time() - t0,
            }]
        else:
            mod_seqs, round_stats = iterative_correct(
                model=net,
                leave_one_seq=seq_tensor,
                item_num=item_num,
                modified_max_seqs_len=25,
                max_insert_num=3,
                rounds=rounds,
                use_rollback=use_rollback,
                rollback_margin=0.0,
                rollback_level=rollback_level,
                pop_aware=pop_aware,
                pop_stats=res['pop_stats'],
                graph_check=graph_check,
                cooc_graph=res['cooc_graph'],
            )
            corrected = mod_seqs[0]

        masked = seqs_normalization_test([corrected], 25, item_num)
        logits = net.forward(masked)
        pred_logits = logits[masked == item_num - 1][0]
        valid_logits = pred_logits[1:item_num - 2]
        probs = torch.softmax(valid_logits, dim=-1)
        top_probs, top_idx = torch.topk(probs, k=5)

    op_names = {0: 'keep', 1: 'delete', 2: 'insert'}
    sequence_view = [
        {
            'id': int(item),
            'name': f'Item #{item}',
            'category': f'{dataset} (pop bucket {res["pop_stats"]["item_bucket"].get(int(item), 4)})',
            'type': op_names.get(int(dec_list[i]), 'keep'),
        }
        for i, item in enumerate(trimmed)
    ]

    recommendations = [
        {
            'rank': r + 1,
            'name': f'Item #{int(idx) + 1}',
            'category': dataset,
            'score': round(float(prob) * 100, 2),
            'confidence': 'High' if float(prob) > 0.01 else 'Normal',
        }
        for r, (prob, idx) in enumerate(zip(top_probs.tolist(), top_idx.tolist()))
    ]

    keeps = sum(1 for d in dec_list if d == 0)
    deletes = sum(1 for d in dec_list if d == 1)
    inserts = sum(1 for d in dec_list if d == 2)
    total_ops = max(1, len(dec_list))

    return {
        'dataset': dataset,
        'mode': 'STEAM lite (CPU)',
        'ckpt_loaded': res['ckpt_loaded'],
        'target_item': target_item,
        'raw_sequence': trimmed,
        'corrected_sequence': corrected,
        'sequence': sequence_view,
        'recommendations': recommendations,
        'round_stats': round_stats,
        'distribution': {
            'keep': round(100 * keeps / total_ops),
            'delete': round(100 * deletes / total_ops),
            'insert': round(100 * inserts / total_ops),
        },
        'runtime_ms': round((time.time() - t0) * 1000, 1),
    }


class StudioHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=FRONTEND_DIR, **kwargs)

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/api/health':
            self._send_json({'ready': True})
            return
        if self.path == '/api/results':
            rows = load_csv_results()
            self._send_json({
                'mode': 'STEAM lite CPU Demo (Beauty, 200 users, epoch 1)',
                'ablations': summarize_results(rows),
                'initial_inference': run_lite_correction({'dataset': 'Beauty', 'rounds': 3, 'rollback': True, 'pop_aware': True, 'graph_check': True}),
            })
            return
        if not os.path.exists(os.path.join(FRONTEND_DIR, self.path.lstrip('/'))) and not self.path.startswith('/api/'):
            self.path = '/index.html'
        return super().do_GET()

    def do_POST(self):
        if self.path == '/api/run':
            length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(length) if length > 0 else b'{}'
            payload = json.loads(raw.decode('utf-8'))
            result = run_lite_correction(payload)
            self._send_json(result)
            return
        self._send_json({'error': 'Not found'}, status=404)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8080)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('0.0.0.0', args.port), StudioHandler)
    print(f'STEAM Core i7 Studio running at http://0.0.0.0:{args.port}')
    server.serve_forever()


if __name__ == '__main__':
    main()
