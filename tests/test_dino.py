import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.dino import dino_loss, update_teacher
from src.evaluation import eval_classifier, knn_eval, weighted_knn
from src.modules.heads import LinearClassifier
from src.probe import build_vit, patch_counts
from src.training import (cross_view_loss, fine_tune, pretrain_dino,
                          train_linear_probe, train_random_vit)


class EvaluationTests(unittest.TestCase):
    def test_batched_votes_and_short_final_batch(self):
        labels = torch.arange(3).repeat_interleave(21)
        bank = DataLoader(TensorDataset(torch.eye(3)[labels], labels), batch_size=12)
        y = torch.arange(197) % 3
        data = TensorDataset(torch.eye(3)[y], y)
        for b in (1, 2, 32, 192):
            with self.subTest(batch_size=b):
                self.assertEqual(knn_eval(nn.Identity(), bank, DataLoader(data, b), 3, "cpu"), 1.)

    def test_vote_weighting(self):
        x = torch.tensor([[1., 0.], [0., 1.], [0., 1.]])
        self.assertEqual(weighted_knn(x, torch.tensor([0, 1, 1]), x[:1], 2, k=3).item(), 0)
        with self.assertRaises(ValueError):
            weighted_knn(x, torch.tensor([0, 1, 1]), x[:1], 2, k=4)

    def test_accuracy_uses_only_seen_labels(self):
        data = TensorDataset(torch.eye(3), torch.tensor([0, 2, 2]))
        loader = DataLoader(data, batch_size=2, drop_last=True)
        self.assertEqual(eval_classifier(nn.Identity(), nn.Identity(), loader, data, "cpu"), .5)

    def test_attention_excludes_cls_and_normalizes(self):
        a = torch.zeros(1, 2, 4, 4)
        a[0, :, 0, :] = torch.tensor([[.8, .15, .03, .02], [.4, .2, .2, .2]])
        self.assertEqual(patch_counts(a).tolist(), [[1, 2]])


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def test_cross_view_pairs(self):
        t = [torch.randn(2, 7) for _ in range(2)]
        s = [torch.randn(2, 7, requires_grad=True) for _ in range(4)]
        c = torch.zeros(7)
        for n, pairs in [(2, [(0, 1), (1, 0)]),
                         (4, [(0, 1), (1, 0), (2, 0), (3, 0), (2, 1), (3, 1)])]:
            loss = cross_view_loss(s[:n], t, c)
            ref = sum(dino_loss(s[i], t[j], c, .1, .04) for i, j in pairs) / len(pairs)
            torch.testing.assert_close(loss, ref)
            loss.backward()
            self.assertTrue(all(x.grad is not None for x in s[:n]))

    def test_ema(self):
        t, s = nn.Linear(2, 1), nn.Linear(2, 1)
        expected = .9 * t.weight.detach() + .1 * s.weight.detach()
        update_teacher(t, s, .9)
        torch.testing.assert_close(t.weight, expected)

    def test_one_training_step_per_crop_mode(self):
        for multi in (True, False):
            batch = [(torch.rand(2, 3, 96, 96), torch.zeros(2))]
            student, teacher, _, _ = pretrain_dino(batch, "cpu", epochs=1, multi_crop=multi)
            self.assertFalse(teacher.x_cls.requires_grad)
            self.assertTrue(torch.isfinite(student.x_cls).all())
            self.assertFalse(torch.equal(teacher.x_cls, student.x_cls))

    def test_fine_tune_unfreezes_and_matches_scratch_head(self):
        net = build_vit().requires_grad_(False)
        batch = [(torch.rand(2, 3, 84, 84), torch.tensor([0, 1]))]
        before = net.x_cls.detach().clone()
        train_linear_probe(net, batch, "cpu", 2, epochs=1)
        self.assertTrue(torch.equal(net.x_cls, before))
        _, head = fine_tune(net, batch, "cpu", 2, epochs=1)
        self.assertFalse(torch.equal(net.x_cls, before))
        _, scratch = train_random_vit(batch, "cpu", 2, epochs=1)
        self.assertIsInstance(head, LinearClassifier)
        self.assertIsInstance(scratch, LinearClassifier)


if __name__ == "__main__":
    unittest.main()
