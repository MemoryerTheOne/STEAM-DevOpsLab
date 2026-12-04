import ast
import inspect
import os
import tempfile
import unittest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

if HAS_TORCH:
    from model import model as SteamModel
    from rollback import iterative_correct, rollback_filter
    from script import init_seeds, seqs_normalization_test

import rollback as rollback_mod


class TestMultiRoundAndRollback(unittest.TestCase):
    def test_no_test_targets_in_rollback(self):
        """Unit test: no test-set targets are accessed inside rollback.py."""
        src = inspect.getsource(rollback_mod)
        tree = ast.parse(src)
        forbidden_names = {'target', 'targets', 'test_neg', 'valid_neg', 'test_file', 'valid_file'}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                self.assertNotIn(node.id, forbidden_names, f'Forbidden target access: {node.id}')
            if isinstance(node, ast.arg):
                self.assertNotIn(node.arg, forbidden_names, f'Forbidden target arg: {node.arg}')

    def test_cooccurrence_graph_train_only(self):
        """Co-occurrence graph is built strictly from the provided train split."""
        with tempfile.TemporaryDirectory() as tmpdir:
            train_path = os.path.join(tmpdir, 'train.dat')
            test_path = os.path.join(tmpdir, 'test.dat')
            with open(train_path, 'w', encoding='utf-8') as f:
                f.write('1,2,3\n1,2,4\n')
            with open(test_path, 'w', encoding='utf-8') as f:
                f.write('99,100\n')

            graph = rollback_mod.build_cooccurrence_graph(train_path, item_num=105)
            self.assertIn(1, graph['item_counts'])
            self.assertIn(2, graph['item_counts'])
            self.assertNotIn(99, graph['item_counts'])
            self.assertNotIn(100, graph['item_counts'])
            self.assertEqual(rollback_mod.get_pmi(graph, 99, 100), 0.0)

    def test_constraints_max_len_60_and_never_delete_last(self):
        """_apply_edits_with_constraints never exceeds len 60 or deletes the last item."""
        raw_seq = list(range(1, 59))  # 58 items, last item is 58
        decisions = [2] * 60  # try to insert everywhere
        decisions[57] = 1     # try to delete the last item (58)
        insert_row = [[77, 78, 79, 80, 81] for _ in range(60)]
        new_seq, _ = rollback_mod._apply_edits_with_constraints(
            raw_seq=raw_seq,
            decisions_row=decisions,
            insert_row=insert_row,
            probs_row=None,
            item_num=104,
            max_len=60,
            max_insert_num=5,
        )
        self.assertLessEqual(len(new_seq), 60)
        self.assertEqual(new_seq[-1], 58)

    @unittest.skipUnless(HAS_TORCH, 'PyTorch not installed in this environment')
    def test_default_single_pass_equals_original(self):
        """With rounds=1 and all new flags off, outputs equal original STEAM."""
        item_num = 54
        init_seeds(0)
        m = SteamModel(dropout_rate=0.0, hidden_unit=16, item_num=item_num, head_num=1, layer_num=1, max_insert_size=5)
        m.eval()

        leave_one_seq = torch.zeros((4, 60), dtype=torch.long)
        leave_one_seq[0, :5] = torch.tensor([1, 2, 3, 4, 5])
        leave_one_seq[1, :4] = torch.tensor([10, 11, 12, 13])
        leave_one_seq[2, :3] = torch.tensor([20, 21, 22])
        leave_one_seq[3, :6] = torch.tensor([5, 6, 7, 8, 9, 10])

        with torch.no_grad():
            dec1, ins1 = m.corrector_inference(leave_one_seq)
            mod1 = m.seqs_correction(dec1, ins1, leave_one_seq)
            masked1 = seqs_normalization_test(mod1, 60, item_num)
            out1 = m.forward(masked1)

            dec2, ins2 = m.corrector_inference(leave_one_seq, return_probs=False)
            mod2 = m.seqs_correction(dec2, ins2, leave_one_seq)
            masked2 = seqs_normalization_test(mod2, 60, item_num)
            out2 = m.forward(masked2)

        self.assertTrue(torch.equal(masked1, masked2))
        self.assertTrue(torch.allclose(out1, out2))

    @unittest.skipUnless(HAS_TORCH, 'PyTorch not installed in this environment')
    def test_rollback_constraints_with_model(self):
        """iterative_correct with rollback never exceeds len 60 or deletes last item."""
        item_num = 54
        init_seeds(0)
        m = SteamModel(dropout_rate=0.0, hidden_unit=16, item_num=item_num, head_num=1, layer_num=1, max_insert_size=5)
        m.eval()

        leave_one_seq = torch.zeros((3, 60), dtype=torch.long)
        leave_one_seq[0, :58] = torch.arange(1, 59) % 50 + 1
        leave_one_seq[1, :5] = torch.tensor([1, 2, 3, 4, 5])
        leave_one_seq[2, :1] = torch.tensor([7])

        last_items = [int(leave_one_seq[0, 57]), 5, 7]
        with torch.no_grad():
            final_seqs, stats = iterative_correct(
                model=m,
                leave_one_seq=leave_one_seq,
                item_num=item_num,
                modified_max_seqs_len=60,
                max_insert_num=5,
                rounds=3,
                use_rollback=True,
                rollback_margin=0.0,
            )
        for seq, last_item in zip(final_seqs, last_items):
            self.assertLessEqual(len(seq), 60)
            self.assertGreaterEqual(len(seq), 1)
            self.assertEqual(seq[-1], last_item)
        self.assertGreaterEqual(len(stats), 1)


if __name__ == '__main__':
    unittest.main()
