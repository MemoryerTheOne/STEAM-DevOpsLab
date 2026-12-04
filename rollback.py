import math
import time
from collections import Counter, defaultdict

try:
    import torch
except ImportError:
    torch = None


def build_item_popularity(train_file, item_num, num_buckets=5):
    """
    Compute item frequencies and popularity buckets strictly from the train split.
    Bucket 0 = hottest (most frequent), Bucket (num_buckets - 1) = coldest.
    """
    counts = Counter()
    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            for tok in line.split(','):
                item_id = int(tok)
                if 0 < item_id < item_num - 2:
                    counts[item_id] += 1

    # Sort items that appear in train by frequency descending
    sorted_items = [item for item, _ in counts.most_common()]
    item_bucket = {}
    if sorted_items:
        total_occ = sum(counts[i] for i in sorted_items)
        target_per_bucket = total_occ / float(num_buckets)
        cum = 0
        bucket_idx = 0
        for item in sorted_items:
            item_bucket[item] = bucket_idx
            cum += counts[item]
            if cum >= (bucket_idx + 1) * target_per_bucket and bucket_idx < num_buckets - 1:
                bucket_idx += 1

    return {
        'counts': counts,
        'item_bucket': item_bucket,
        'num_buckets': num_buckets,
    }


def build_cooccurrence_graph(train_file, item_num, window_size=5):
    """
    Build a symmetric item-item PMI co-occurrence graph strictly from the train split.
    """
    item_counts = Counter()
    pair_counts = defaultdict(int)
    total_pairs = 0
    total_items = 0

    with open(train_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            seq = [int(x) for x in line.split(',') if 0 < int(x) < item_num - 2]
            n = len(seq)
            for i in range(n):
                u = seq[i]
                item_counts[u] += 1
                total_items += 1
                end = min(n, i + window_size + 1)
                for j in range(i + 1, end):
                    v = seq[j]
                    if u == v:
                        continue
                    a, b = (u, v) if u < v else (v, u)
                    pair_counts[(a, b)] += 1
                    total_pairs += 1

    pmi = {}
    if total_pairs > 0 and total_items > 0:
        for (a, b), c_ab in pair_counts.items():
            p_ab = c_ab / float(total_pairs)
            p_a = item_counts[a] / float(total_items)
            p_b = item_counts[b] / float(total_items)
            denom = p_a * p_b
            if denom > 0 and p_ab > 0:
                val = math.log2(p_ab / denom)
                pmi[(a, b)] = val

    return {
        'pmi': pmi,
        'item_counts': item_counts,
        'total_pairs': total_pairs,
    }


def get_pmi(graph, u, v):
    if u == v or graph is None:
        return 0.0
    a, b = (u, v) if u < v else (v, u)
    return graph['pmi'].get((a, b), 0.0)


def neighbor_graph_score(seq, pos, item_id, graph, radius=2):
    """Average PMI between `item_id` and its neighbors around `pos` in `seq`."""
    if graph is None or not seq:
        return 0.0
    start = max(0, pos - radius)
    end = min(len(seq), pos + radius + 1)
    scores = []
    for idx in range(start, end):
        if idx == pos:
            continue
        scores.append(get_pmi(graph, item_id, seq[idx]))
    if not scores:
        return 0.0
    return sum(scores) / float(len(scores))


def _seqs_to_tensor(seqs_list, max_len, device):
    batch_size = len(seqs_list)
    tensor = torch.zeros((batch_size, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs_list):
        trimmed = s[-max_len:] if len(s) > max_len else s
        if trimmed:
            tensor[i, :len(trimmed)] = torch.tensor(trimmed, dtype=torch.long, device=device)
    return tensor


def _tensor_to_clean_lists(seqs_tensor, item_num):
    eos_id = item_num - 2
    mask_id = item_num - 1
    out = []
    for row in seqs_tensor.tolist():
        out.append([x for x in row if x != 0 and x != eos_id and x != mask_id])
    return out


def _apply_edits_with_constraints(
    raw_seq,
    decisions_row,
    insert_row,
    probs_row,
    item_num,
    max_len=60,
    max_insert_num=5,
    pop_aware=False,
    pop_stats=None,
    graph_check=False,
    cooc_graph=None,
    graph_insert_thresh=0.0,
    graph_delete_thresh=1.0,
):
    """
    Apply keep/delete/insert decisions for a single sequence while enforcing:
    - Never delete the last non-padding item.
    - Max `max_insert_num` inserts per position.
    - Max sequence length `max_len`.
    - Optional `pop_aware` delete confidence threshold.
    - Optional `graph_check` PMI consistency for inserts and deletes.

    Returns (new_seq, edit_ops) where edit_ops is a list of edit descriptors
    for potential edit-level rollback.
    """
    eos_id = item_num - 2
    mask_id = item_num - 1
    seq_len = len(raw_seq)
    if seq_len == 0:
        return [], []

    # Bucket-specific delete confidence thresholds (0=hot .. 4=cold)
    bucket_del_thresh = {0: 0.50, 1: 0.50, 2: 0.55, 3: 0.65, 4: 0.80}

    new_seq = []
    edit_ops = []

    for pos in range(seq_len):
        item = raw_seq[pos]
        dec = int(decisions_row[pos])

        # Never delete the last item (matches STEAM)
        if dec == 1 and pos == seq_len - 1:
            dec = 0

        # Pop-aware: stricter delete confidence for cold items
        if dec == 1 and pop_aware and probs_row is not None and pop_stats is not None:
            del_prob = float(probs_row[pos, 1])
            bucket = pop_stats['item_bucket'].get(item, pop_stats['num_buckets'] - 1)
            thresh = bucket_del_thresh.get(bucket, 0.80)
            if del_prob < thresh:
                dec = 0

        # Graph-check: veto deleting an item that has strong PMI with neighbors
        if dec == 1 and graph_check and cooc_graph is not None:
            g_score = neighbor_graph_score(raw_seq, pos, item, cooc_graph)
            if g_score >= graph_delete_thresh:
                dec = 0

        if dec == 1:
            edit_ops.append(('delete', pos, [item]))
            continue

        if dec == 2:
            ins_items = []
            for cand in insert_row[pos][:max_insert_num]:
                cand = int(cand)
                if cand == eos_id or cand == 0 or cand == mask_id:
                    break
                if graph_check and cooc_graph is not None:
                    g_score = neighbor_graph_score(raw_seq, pos, cand, cooc_graph)
                    if g_score < graph_insert_thresh:
                        continue
                ins_items.append(cand)
            if ins_items:
                edit_ops.append(('insert', pos, ins_items))
                new_seq.extend(ins_items)

        new_seq.append(item)

    if len(new_seq) > max_len:
        new_seq = new_seq[-max_len:]

    return new_seq, edit_ops


def _apply_single_edit(raw_seq, edit_op, max_len=60):
    """Apply one ('delete'|'insert', pos, items) op to `raw_seq`."""
    kind, pos, items = edit_op
    if kind == 'delete':
        if pos >= len(raw_seq) - 1:
            return list(raw_seq)
        res = raw_seq[:pos] + raw_seq[pos + 1:]
    elif kind == 'insert':
        res = raw_seq[:pos] + list(items) + raw_seq[pos:]
    else:
        res = list(raw_seq)
    if len(res) > max_len:
        res = res[-max_len:]
    return res


def rollback_filter(
    model,
    prev_seqs,
    proposed_seqs,
    edit_ops_batch,
    max_len=60,
    rollback_margin=0.0,
    rollback_level='seq',
    device=None,
):
    """
    Label-free rollback filter using batched pseudo-log-likelihood (PLL).
    Never accesses any ground-truth test target.

    Returns (accepted_seqs, num_accepted_edits, num_rolled_back_edits).
    """
    if device is None:
        device = next(model.parameters()).device

    batch_size = len(prev_seqs)
    changed_indices = [i for i in range(batch_size) if proposed_seqs[i] != prev_seqs[i]]
    if not changed_indices:
        return [list(s) for s in prev_seqs], 0, 0

    prev_tensor = _seqs_to_tensor([prev_seqs[i] for i in changed_indices], max_len, device)
    pll_prev = model.compute_pll(prev_tensor)

    accepted = [list(s) for s in prev_seqs]
    num_accepted = 0
    num_rolled_back = 0

    if rollback_level == 'edit':
        # Test each edit group separately against prev_seq
        cand_seqs = []
        cand_meta = []  # (orig_idx, changed_pos_idx, edit_op)
        for c_idx, orig_idx in enumerate(changed_indices):
            for op in edit_ops_batch[orig_idx]:
                cand = _apply_single_edit(prev_seqs[orig_idx], op, max_len=max_len)
                if cand != prev_seqs[orig_idx]:
                    cand_seqs.append(cand)
                    cand_meta.append((orig_idx, c_idx, op))

        if not cand_seqs:
            return accepted, 0, 0

        cand_tensor = _seqs_to_tensor(cand_seqs, max_len, device)
        pll_cands = model.compute_pll(cand_tensor)

        kept_ops_by_seq = defaultdict(list)
        for k, (orig_idx, c_idx, op) in enumerate(cand_meta):
            gain = float(pll_cands[k] - pll_prev[c_idx])
            if gain > rollback_margin:
                kept_ops_by_seq[orig_idx].append(op)
                num_accepted += 1
            else:
                num_rolled_back += 1

        # Reconstruct sequences using only accepted edits (applied from right to left)
        for orig_idx, ops in kept_ops_by_seq.items():
            seq = list(prev_seqs[orig_idx])
            for kind, pos, items in sorted(ops, key=lambda x: x[1], reverse=True):
                if kind == 'delete' and pos < len(seq) - 1:
                    seq = seq[:pos] + seq[pos + 1:]
                elif kind == 'insert':
                    seq = seq[:pos] + list(items) + seq[pos:]
            if len(seq) > max_len:
                seq = seq[-max_len:]
            accepted[orig_idx] = seq

        return accepted, num_accepted, num_rolled_back

    # Default: sequence-level rollback
    prop_tensor = _seqs_to_tensor([proposed_seqs[i] for i in changed_indices], max_len, device)
    pll_prop = model.compute_pll(prop_tensor)

    for c_idx, orig_idx in enumerate(changed_indices):
        gain = float(pll_prop[c_idx] - pll_prev[c_idx])
        n_ops = max(1, len(edit_ops_batch[orig_idx]))
        if gain > rollback_margin:
            accepted[orig_idx] = list(proposed_seqs[orig_idx])
            num_accepted += n_ops
        else:
            num_rolled_back += n_ops

    return accepted, num_accepted, num_rolled_back


def iterative_correct(
    model,
    leave_one_seq,
    item_num,
    modified_max_seqs_len=60,
    max_insert_num=5,
    rounds=1,
    use_rollback=False,
    rollback_margin=0.0,
    rollback_level='seq',
    pop_aware=False,
    pop_stats=None,
    graph_check=False,
    cooc_graph=None,
):
    """
    Multi-round sequence correction with optional rollback check, pop-aware
    delete thresholding, and train-only co-occurrence graph check.

    Returns (final_seqs_list, round_stats).
    """
    device = leave_one_seq.device
    current_seqs = _tensor_to_clean_lists(leave_one_seq, item_num)
    round_stats = []

    for r in range(1, rounds + 1):
        t0 = time.time()
        seq_tensor = _seqs_to_tensor(current_seqs, modified_max_seqs_len, device)

        if pop_aware:
            decisions, insert_seqs, probs = model.corrector_inference(seq_tensor, return_probs=True)
        else:
            decisions, insert_seqs = model.corrector_inference(seq_tensor, return_probs=False)
            probs = None

        decisions_list = decisions.tolist()
        insert_list = insert_seqs.tolist()
        probs_cpu = probs.detach().cpu() if probs is not None else None

        proposed_seqs = []
        edit_ops_batch = []
        for i in range(len(current_seqs)):
            p_row = probs_cpu[i] if probs_cpu is not None else None
            prop, ops = _apply_edits_with_constraints(
                current_seqs[i],
                decisions_list[i],
                insert_list[i],
                p_row,
                item_num=item_num,
                max_len=modified_max_seqs_len,
                max_insert_num=max_insert_num,
                pop_aware=pop_aware,
                pop_stats=pop_stats,
                graph_check=graph_check,
                cooc_graph=cooc_graph,
            )
            proposed_seqs.append(prop)
            edit_ops_batch.append(ops)

        edits_proposed = sum(len(ops) for ops in edit_ops_batch)

        if use_rollback:
            accepted_seqs, edits_accepted, edits_rolled_back = rollback_filter(
                model=model,
                prev_seqs=current_seqs,
                proposed_seqs=proposed_seqs,
                edit_ops_batch=edit_ops_batch,
                max_len=modified_max_seqs_len,
                rollback_margin=rollback_margin,
                rollback_level=rollback_level,
                device=device,
            )
        else:
            accepted_seqs = proposed_seqs
            edits_accepted = edits_proposed
            edits_rolled_back = 0

        num_changed = sum(1 for a, b in zip(current_seqs, accepted_seqs) if a != b)
        pct_changed = (100.0 * num_changed / len(current_seqs)) if current_seqs else 0.0
        elapsed = time.time() - t0

        round_stats.append({
            'round': r,
            'num_seqs': len(current_seqs),
            'num_changed': num_changed,
            'pct_changed': pct_changed,
            'edits_proposed': edits_proposed,
            'edits_accepted': edits_accepted,
            'edits_rolled_back': edits_rolled_back,
            'runtime_sec': elapsed,
        })

        if num_changed == 0:
            break
        current_seqs = accepted_seqs

    return current_seqs, round_stats
