import argparse
import os
import time
import numpy as np
import torch
import torch.utils.data as Data
import torch.optim as optim
from torch import nn
from model import model
from dataLoader import TrainDataset, ValidDataset, TestDataset
from script import (
    init_seeds, xavier_init, seqs_normalization, seqs_normalization_test,
    evaluate_function, evaluate_full_ranking, evaluate_by_popularity_buckets,
    get_metrics, cal_similarity, stat_operation,
)
from rollback import build_cooccurrence_graph, build_item_popularity, iterative_correct

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    parser.add_argument('-tf', type=str, default='./Beauty/train.dat', help='path of training dataset (for train-only pop/graph)')
    parser.add_argument('-ef', type=str, default='./Beauty/test.dat', help='path of test dataset')
    parser.add_argument('-en', type=str, default='./Beauty/test_neg.dat', help='path of test dataset(negative instance)')
    parser.add_argument('-b', type=int, default=256, help='batch_size')
    parser.add_argument('-dr', type=float, default=0.5, help='normalization')
    parser.add_argument('-hd', type=int, default=64, help='hidden_layer_dimension')
    parser.add_argument('-hn', type=int, default=1, help='hidden_layer_dimension')
    parser.add_argument('-ln', type=int, default=1, help='number_of_transformer_layer')
    parser.add_argument('-o', type=str, default='./save_model/', help='save_path')
    parser.add_argument('-n', type=int, default=12104, help='item_num')  # Beauty dataset contains 12101 items, plus padding, EOS, mask
    parser.add_argument('-ml', type=int, default=50, help='max_seqs_len')
    parser.add_argument('-mml', type=int, default=60, help='modified_max_seqs_len')
    parser.add_argument('-mi', type=int, default=5, help='max_insert_num')
    parser.add_argument('-e', type=int, help='epoch to be evaluate')
    parser.add_argument('--rounds', type=int, default=1, help='number of iterative correction rounds at inference')
    parser.add_argument('--rollback', action='store_true', default=False, help='enable label-free PLL rollback check')
    parser.add_argument('--rollback_margin', type=float, default=0.0, help='minimum PLL gain required to accept edit')
    parser.add_argument('--rollback_level', type=str, default='seq', choices=['seq', 'edit'], help='sequence-level or edit-level rollback')
    parser.add_argument('--pop_aware', action='store_true', default=False, help='stricter delete threshold for rare items')
    parser.add_argument('--graph_check', action='store_true', default=False, help='train-only co-occurrence PMI check for inserts/deletes')
    parser.add_argument('--full_ranking', action='store_true', default=False, help='also compute full-ranking metrics separately')
    parser.add_argument('--log_buckets', action='store_true', default=False, help='also log metrics per 5 train popularity buckets')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--lite', action='store_true', default=False, help='reduce model/batch/data size for laptop CPU (e.g. Core i7 7th gen)')
    args = parser.parse_args()
    test_file = args.ef
    test_neg_file = args.en
    batch_size = args.b
    dropout_rate = args.dr
    hidden_unit = args.hd
    head_num = args.hn
    layer_num = args.ln
    save_path = args.o
    item_num = args.n
    max_seqs_len = args.ml
    modified_max_seqs_len = args.mml
    max_insert_num = args.mi
    epoch = args.e
    num_workers = 4
    lite_max_users = None

    if args.lite:
        batch_size = min(batch_size, 32)
        hidden_unit = min(hidden_unit, 32)
        max_seqs_len = min(max_seqs_len, 20)
        modified_max_seqs_len = min(modified_max_seqs_len, 25)
        max_insert_num = min(max_insert_num, 3)
        num_workers = 0
        lite_max_users = 2000
        print(f'[lite mode] batch_size={batch_size}, hidden_unit={hidden_unit}, max_len={max_seqs_len}/{modified_max_seqs_len}, max_insert={max_insert_num}, max_users={lite_max_users}')

    init_seeds(args.seed)

    use_multiround_pipeline = (
        args.rounds > 1 or args.rollback or args.pop_aware or args.graph_check
    )
    pop_stats = build_item_popularity(args.tf, item_num, num_buckets=5) if (args.pop_aware or args.log_buckets) else None
    cooc_graph = build_cooccurrence_graph(args.tf, item_num) if args.graph_check else None

    dataset = TestDataset(test_file, test_neg_file, item_num, modified_max_seqs_len)
    if lite_max_users is not None:
        dataset.test_data = [s[-modified_max_seqs_len:] for s in dataset.test_data[:lite_max_users]]
        dataset.test_neg_data = dataset.test_neg_data[:lite_max_users]
    dataloader = Data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model = model(dropout_rate, hidden_unit, item_num, head_num, layer_num, max_insert_num)
    ckpt_path = os.path.join(save_path, 'model', f'steam-{epoch}.pth')
    if not os.path.exists(ckpt_path):
        alt_ckpt = os.path.join(save_path, f'steam-{epoch}.pth')
        if os.path.exists(alt_ckpt):
            ckpt_path = alt_ckpt
    map_loc = None if torch.cuda.is_available() else torch.device('cpu')
    model.load_state_dict(torch.load(ckpt_path, map_location=map_loc))
    if torch.cuda.is_available():
        model.cuda()
    model.eval()

    total_result = []  # For the modified part of the dataset, the metrics before modification
    total_result_modified = []  # For the modified part of the dataset, the metrics after modification
    total_result2 = []  # For the unmodified part of the dataset, the metrics before modification
    total_result_modified2 = []  # For the unmodified part of the dataset, the metrics after modification (equal to the upper one)
    seq_list = []
    seq_mod_list = []
    indices = []

    with torch.no_grad():
        index = 0
        for batch in dataloader:
            _, test_neg, masked_seq, leave_one_seq, target = batch
            if torch.cuda.is_available():
                test_neg = test_neg.cuda()
                masked_seq = masked_seq.cuda()
                leave_one_seq = leave_one_seq.cuda()
                target = target.cuda()
            # original sequence
            recommender_output = model.forward(masked_seq)
            recommender_output = recommender_output[masked_seq == item_num - 1]
            result = evaluate_function(recommender_output, target, test_neg)
            # corrected sequence
            if not use_multiround_pipeline:
                full_layer_output_ori, insert_net_output_ori = model.corrector_inference(leave_one_seq)
                modified_leave_one_seqs = model.seqs_correction(full_layer_output_ori, insert_net_output_ori,
                                                                leave_one_seq)
            else:
                modified_leave_one_seqs, _ = iterative_correct(
                    model=model,
                    leave_one_seq=leave_one_seq,
                    item_num=item_num,
                    modified_max_seqs_len=modified_max_seqs_len,
                    max_insert_num=max_insert_num,
                    rounds=args.rounds,
                    use_rollback=args.rollback,
                    rollback_margin=args.rollback_margin,
                    rollback_level=args.rollback_level,
                    pop_aware=args.pop_aware,
                    pop_stats=pop_stats,
                    graph_check=args.graph_check,
                    cooc_graph=cooc_graph,
                )
            modified_masked_seqs = seqs_normalization_test(modified_leave_one_seqs, modified_max_seqs_len, item_num)
            if torch.cuda.is_available():
                modified_masked_seqs = modified_masked_seqs.cuda()
            recommender_modified_output = model.forward(modified_masked_seqs)
            recommender_modified_output = recommender_modified_output[modified_masked_seqs == item_num - 1]
            result_modified = evaluate_function(recommender_modified_output, target, test_neg)
            similarity = cal_similarity(masked_seq, modified_masked_seqs)
            for sim, res, res_mod, seq, seq_mod in zip(similarity, result, result_modified, masked_seq,
                                                       modified_masked_seqs):
                if sim == 0:
                    total_result.append(res)
                    total_result_modified.append(res_mod)
                    seq_list.append(seq.tolist())
                    seq_mod_list.append(seq_mod.tolist())
                    indices.append(index)
                else:
                    total_result2.append(res)
                    total_result_modified2.append(res_mod)
                index += 1

    total_result_dict = {'epoch': epoch}
    total_result_dict['recall@5'] = get_metrics('recall@5', total_result)
    total_result_dict['recall@10'] = get_metrics('recall@10', total_result)
    total_result_dict['recall@20'] = get_metrics('recall@20', total_result)
    total_result_dict['mrr@5'] = get_metrics('mrr@5', total_result)
    total_result_dict['mrr@10'] = get_metrics('mrr@10', total_result)
    total_result_dict['mrr@20'] = get_metrics('mrr@20', total_result)
    total_result_dict['sum'] = total_result_dict['recall@5'] + total_result_dict['recall@10'] + \
                               total_result_dict['recall@20'] + total_result_dict['mrr@5'] + \
                               total_result_dict['mrr@10'] + total_result_dict['mrr@20']
    print(total_result_dict)

    total_result_dict_modified = {'epoch': epoch}
    total_result_dict_modified['recall@5'] = get_metrics('recall@5', total_result_modified)
    total_result_dict_modified['recall@10'] = get_metrics('recall@10', total_result_modified)
    total_result_dict_modified['recall@20'] = get_metrics('recall@20', total_result_modified)
    total_result_dict_modified['mrr@5'] = get_metrics('mrr@5', total_result_modified)
    total_result_dict_modified['mrr@10'] = get_metrics('mrr@10', total_result_modified)
    total_result_dict_modified['mrr@20'] = get_metrics('mrr@20', total_result_modified)
    total_result_dict_modified['sum'] = total_result_dict_modified['recall@5'] + total_result_dict_modified[
        'recall@10'] + total_result_dict_modified['recall@20'] + total_result_dict_modified['mrr@5'] + \
                                        total_result_dict_modified['mrr@10'] + total_result_dict_modified['mrr@20']
    print(total_result_dict_modified)

    total_result_dict2 = {'epoch': epoch}
    total_result_dict2['recall@5'] = get_metrics('recall@5', total_result2)
    total_result_dict2['recall@10'] = get_metrics('recall@10', total_result2)
    total_result_dict2['recall@20'] = get_metrics('recall@20', total_result2)
    total_result_dict2['mrr@5'] = get_metrics('mrr@5', total_result2)
    total_result_dict2['mrr@10'] = get_metrics('mrr@10', total_result2)
    total_result_dict2['mrr@20'] = get_metrics('mrr@20', total_result2)
    total_result_dict2['sum'] = total_result_dict2['recall@5'] + total_result_dict2['recall@10'] + \
                                total_result_dict2['recall@20'] + total_result_dict2['mrr@5'] + \
                                total_result_dict2['mrr@10'] + total_result_dict2['mrr@20']
    print(total_result_dict2)

    total_result_dict_modified2 = {'epoch': epoch}
    total_result_dict_modified2['recall@5'] = get_metrics('recall@5', total_result_modified2)
    total_result_dict_modified2['recall@10'] = get_metrics('recall@10', total_result_modified2)
    total_result_dict_modified2['recall@20'] = get_metrics('recall@20', total_result_modified2)
    total_result_dict_modified2['mrr@5'] = get_metrics('mrr@5', total_result_modified2)
    total_result_dict_modified2['mrr@10'] = get_metrics('mrr@10', total_result_modified2)
    total_result_dict_modified2['mrr@20'] = get_metrics('mrr@20', total_result_modified2)
    total_result_dict_modified2['sum'] = total_result_dict_modified2['recall@5'] + total_result_dict_modified2[
        'recall@10'] + total_result_dict_modified2['recall@20'] + total_result_dict_modified2['mrr@5'] + \
                                         total_result_dict_modified2['mrr@10'] + total_result_dict_modified2['mrr@20']
    print(total_result_dict_modified2)

    with open(save_path + 'evaluate_on_mod.txt', 'w') as f:
        for index, res, res_mod, seq, seq_mod in zip(indices, total_result, total_result_modified, seq_list,
                                                     seq_mod_list):
            result = {'index': index, 'seq_ori': seq, 'seq_mod': seq_mod, 'res_ori': res, 'res_mod': res_mod}
            f.write(str(result) + '\n')
        f.write(str(total_result_dict) + '\n')
        f.write(str(total_result_dict_modified) + '\n')
        f.write(str(total_result_dict2) + '\n')
        f.write(str(total_result_dict_modified2) + '\n')
