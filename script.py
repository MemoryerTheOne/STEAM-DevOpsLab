import random
import numpy as np
import torch
from torch import nn
from torch.backends import cudnn


def init_seeds(seed=0, cuda_deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda_deterministic:
        cudnn.deterministic = True
        cudnn.benchmark = False
    else:
        cudnn.deterministic = False
        cudnn.benchmark = True


def xavier_init(model):
    for name, par in model.named_parameters():
        if 'weight' in name and len(par.shape) >= 2:
            nn.init.xavier_normal_(par)
        elif 'bias' in name:
            nn.init.constant_(par, 0.0)


def seqs_normalization_test(modified_leave_one_seqs, modified_max_seqs_len, item_num):
    """
    :param item_num
    :param modified_max_seqs_len
    :param modified_leave_one_seqs: list[list]
    :return: (batch_size,seqs_len)
    """
    modified_masked_seqs = []
    for k, v in enumerate(modified_leave_one_seqs):
        # if sequence length exceeds (modified_max_sequence_len-1), delete the previous part of the sequence
        if len(v) > modified_max_seqs_len - 1:
            masked_seqs_insert = modified_leave_one_seqs[k][1 - modified_max_seqs_len:]
            masked_seqs_insert.append(item_num - 1)
            modified_masked_seqs.append(masked_seqs_insert)
        elif len(v) <= modified_max_seqs_len-1:
            masked_seqs_insert = modified_leave_one_seqs[k].copy()
            masked_seqs_insert.append(item_num - 1)
            masked_seqs_insert += [0] * (modified_max_seqs_len-len(masked_seqs_insert))
            modified_masked_seqs.append(masked_seqs_insert)
    modified_masked_seqs = torch.tensor(modified_masked_seqs, dtype=torch.long)
    return modified_masked_seqs


def seqs_normalization(modified_seqs, modified_max_seqs_len, item_num, mask_prob):
    """
    :param item_num
    :param modified_max_seqs_len
    :param modified_seqs: list[list]
    :param mask_prob
    :return: tensor(batch_size,seqs_len)
    """
    modified_masked_seqs = torch.zeros([len(modified_seqs), modified_max_seqs_len], dtype=torch.long)
    modified_rec_loss_mask = torch.zeros([len(modified_seqs), modified_max_seqs_len], dtype=torch.float)
    modified_ori_seqs = torch.zeros([len(modified_seqs), modified_max_seqs_len], dtype=torch.long)
    for k, v in enumerate(modified_seqs):
        # If sequence length exceeds (modified_max_sequence_len-1), delete the previous part of the sequence
        if len(v) > modified_max_seqs_len:
            temp_modified_seqs = v[- modified_max_seqs_len:]
            temp_modified_seqs = torch.tensor(temp_modified_seqs, dtype=torch.long)
            modified_ori_seqs[k] = temp_modified_seqs
            modified_rec_loss_mask[k][np.random.rand(modified_max_seqs_len) < mask_prob] = 1
            temp_modified_seqs[modified_rec_loss_mask[k] == 1] = item_num - 1
            modified_masked_seqs[k] = temp_modified_seqs
        elif modified_max_seqs_len >= len(v) > 0:
            padding_mask = torch.zeros([modified_max_seqs_len], dtype=torch.float)
            padding_mask[:len(v)] = 1
            temp_modified_seqs = v + [0] * (modified_max_seqs_len - len(v))
            temp_modified_seqs = torch.tensor(temp_modified_seqs, dtype=torch.long)
            modified_ori_seqs[k] = temp_modified_seqs
            modified_rec_loss_mask[k][np.random.rand(modified_max_seqs_len) < mask_prob] = 1
            modified_rec_loss_mask[k] = modified_rec_loss_mask[k]*padding_mask
            temp_modified_seqs[modified_rec_loss_mask[k] == 1] = item_num - 1
            modified_masked_seqs[k] = temp_modified_seqs
        # If the sequence length is 0, set the first time step to EOS so as to avoid nan error
        else:
            temp_modified_seqs = v + [item_num - 2] + [0] * (modified_max_seqs_len - 1)  # avoid the nan error
            temp_modified_seqs = torch.tensor(temp_modified_seqs, dtype=torch.long)             
            modified_masked_seqs[k] = temp_modified_seqs
    return modified_masked_seqs, modified_rec_loss_mask, modified_ori_seqs


def evaluate_function(output, positives, negatives):
    result = [{} for _ in range(len(output))]
    for i in range(len(output)):
        pos_score = output[i][positives[i]]
        neg_scores = output[i][negatives[i]]
        success = ((neg_scores - pos_score) < 0).sum()
        success = int(success)
        if 99 - success < 5:
            result[i]['recall@5'] = 1.0
            result[i]['mrr@5'] = 1 / (99 - success + 1)
        else:
            result[i]['recall@5'] = 0.0
            result[i]['mrr@5'] = 0.0
        if 99 - success < 10:
            result[i]['recall@10'] = 1.0
            result[i]['mrr@10'] = 1 / (99 - success + 1)
        else:
            result[i]['recall@10'] = 0.0
            result[i]['mrr@10'] = 0.0
        if 99 - success < 20:
            result[i]['recall@20'] = 1.0
            result[i]['mrr@20'] = 1 / (99 - success + 1)
        else:
            result[i]['recall@20'] = 0.0
            result[i]['mrr@20'] = 0.0
    return result


def get_metrics(metrics_name,total_result):
    if not total_result:
        return 0.0
    if metrics_name == 'recall@5':
        recall5 = 0.0
        for i in total_result:
            recall5 += i['recall@5']
        return recall5 / len(total_result)
    elif metrics_name == 'mrr@5':
        mrr5 = 0.0
        for i in total_result:
            mrr5 += i['mrr@5']
        return mrr5 / len(total_result)
    elif metrics_name == 'recall@10':
        recall10 = 0.0
        for i in total_result:
            recall10 += i['recall@10']
        return recall10 / len(total_result)
    elif metrics_name == 'mrr@10':
        mrr10 = 0.0
        for i in total_result:
            mrr10 += i['mrr@10']
        return mrr10 / len(total_result)
    elif metrics_name == 'recall@20':
        recall20 = 0.0
        for i in total_result:
            recall20 += i['recall@20']
        return recall20 / len(total_result)
    elif metrics_name == 'mrr@20':
        mrr20 = 0.0
        for i in total_result:
            mrr20 += i['mrr@20']
        return mrr20 / len(total_result)
    else:
        raise Exception("error!")


def cal_similarity(masked_seq, modified_masked_seqs):
    # This function is to calculate how many sequences are modified
    similarity = []
    for i in range(len(masked_seq)):
        if masked_seq[i].equal(modified_masked_seqs[i]):
            similarity.append(1)
        else:
            similarity.append(0)
    return similarity


def stat_operation(full_layer_output_ori, leave_one_seq):
    # Calculate the proportion of keep operation, delete operation and insert operation
    operation = []
    for i in range(len(full_layer_output_ori)):
        decision = full_layer_output_ori[i][leave_one_seq[i] != 0]
        operation.append([int((decision == 0).sum()), int((decision == 1).sum()), int((decision == 2).sum())])
    return operation


def evaluate_full_ranking(output, positives, item_num):
    """
    Full-ranking evaluation over all valid items (1 .. item_num - 3).
    Excludes padding (0), EOS (item_num - 2), and mask (item_num - 1).
    Never mix these numbers with 99-sampled-negative metrics.
    """
    valid_scores = output[:, 1:item_num - 2]  # (batch, item_num - 3), index 0 -> item 1
    pos_idx = (positives - 1).unsqueeze(1)
    pos_scores = valid_scores.gather(1, pos_idx)
    # Rank = 1 + number of items strictly greater than positive score
    ranks = (valid_scores > pos_scores).sum(dim=1) + 1
    result = []
    for r in ranks.tolist():
        entry = {}
        for k in (5, 10, 20):
            if r <= k:
                entry[f'recall@{k}'] = 1.0
                entry[f'mrr@{k}'] = 1.0 / r
            else:
                entry[f'recall@{k}'] = 0.0
                entry[f'mrr@{k}'] = 0.0
        result.append(entry)
    return result


def evaluate_by_popularity_buckets(total_result, targets, item_bucket, num_buckets=5):
    """
    Group per-user metric dicts into `num_buckets` popularity buckets (0=hot .. cold).
    """
    buckets = {b: [] for b in range(num_buckets)}
    for res, tgt in zip(total_result, targets):
        b = item_bucket.get(int(tgt), num_buckets - 1)
        buckets[b].append(res)

    summary = {}
    for b in range(num_buckets):
        rows = buckets[b]
        if not rows:
            summary[b] = {'count': 0, 'recall@5': 0.0, 'recall@10': 0.0, 'mrr@5': 0.0, 'mrr@10': 0.0}
        else:
            summary[b] = {
                'count': len(rows),
                'recall@5': get_metrics('recall@5', rows),
                'recall@10': get_metrics('recall@10', rows),
                'mrr@5': get_metrics('mrr@5', rows),
                'mrr@10': get_metrics('mrr@10', rows),
            }
    return summary


def aggregate_seed_metrics(values, baseline_values=None):
    """
    Compute mean, sample std, and optional paired t-statistic against `baseline_values`.
    """
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean()) if arr.size else 0.0
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    out = {'mean': mean, 'std': std}
    if baseline_values is not None and len(baseline_values) == len(values) and len(values) > 1:
        diff = arr - np.asarray(baseline_values, dtype=np.float64)
        diff_std = float(diff.std(ddof=1))
        if diff_std > 0:
            t_stat = float(diff.mean() / (diff_std / np.sqrt(len(diff))))
        else:
            t_stat = 0.0
        out['t_stat'] = t_stat
        try:
            from scipy import stats
            _, p_val = stats.ttest_rel(arr, np.asarray(baseline_values, dtype=np.float64))
            out['p_value'] = float(p_val)
        except ImportError:
            out['p_value'] = None
    return out
