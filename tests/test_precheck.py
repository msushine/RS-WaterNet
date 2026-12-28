"""回归测试只检查数据、前向和梯度，不更新参数或训练模型。"""
from collections import Counter
from unittest import TestCase
from unittest.mock import patch

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from rswater.data import TrainImages, read_index, reserved
from rswater.model import RSWaterNet, quantize
from rswater.precheck import probe_plan, summarize
from rswater.training import batches


class PrecheckTests(TestCase):
    def test_fresh_ids_no_leakage_and_stable_accumulation(self):
        data = read_index()
        plan = probe_plan(data, 2026)
        self.assertEqual(len(plan), 16)
        self.assertTrue(set(plan) <= {r["file"] for r in data["train"]})
        held = {uid for ids in plan.values() for uid in ids}
        self.assertEqual(len(held), 48)
        self.assertFalse(held & reserved(data))

        def sequence(batch):
            cfg = dict(seed=2026, batch_size=batch, accumulate=4//batch)
            samples, updates = [], 0
            with patch.object(TrainImages, "__getitem__", lambda ds,i: torch.tensor(i)):
                for images, ids, files, fraction, update in batches(data,cfg,"precheck",0,300):
                    self.assertEqual(fraction, batch/4)
                    for i, filename in zip(images.tolist(), files):
                        self.assertEqual(list(plan)[i], filename)
                    samples.extend(zip(files, ids))
                    if update:
                        updates += 1
                        self.assertEqual(sorted(Counter(r[0] for r in samples[-4:]).values()),[2,2])
            self.assertEqual(updates,300)
            return samples

        samples = sequence(4)
        self.assertEqual(samples, sequence(2))
        sequence_ids = {uid for _,uid in samples}
        self.assertEqual(len(sequence_ids),1200)
        self.assertFalse(sequence_ids & (reserved(data) | held))
        self.assertEqual(Counter(f for f,_ in samples[:32]), Counter({f:2 for f in plan}))

    def test_full_size_quantization_keeps_message_gradients(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            net = RSWaterNet().eval()
            x = torch.randint(0, 256, (1,3,1024,1024)).float()/255
            bits = torch.randint(0,2,(1,63)).float()
            img = net.embed(x, bits)
            self.assertEqual(img.shape, x.shape)
            with torch.no_grad():
                torch.testing.assert_close(img, quantize(net.embed_float(x,bits)))
                torch.testing.assert_close(img*255, (img*255).round())
            loss = binary_cross_entropy_with_logits(net.decoder(img),bits)
            grad, = torch.autograd.grad(loss,net.encoder.message.fc.weight)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().max().item(), 0)

    def test_wrong_swaps_and_unchanged_pixels_cannot_pass(self):
        rows = [dict(file="a", id=uid, observed=uid, original_observed=None,
                     float_observed=uid, errors=0, float_errors=0, png_exact=True,
                     changed_pixels=100, distinct_copies=True,
                     mean_abs_delta_before=.2,mean_abs_delta_after=.17)
                for uid in ("000000001","000000002","000000003")]
        self.assertTrue(summarize(rows)["all_passed"])
        rows[2]["changed_pixels"] = 0
        self.assertFalse(summarize(rows)["all_passed"])
        rows[2]["changed_pixels"] = 100
        rows[1]["observed"] = rows[2]["observed"] = rows[0]["id"]
        for r in rows:
            r["distinct_copies"] = False
        stats = summarize(rows)
        self.assertEqual((stats["png_correct"], stats["png_total"]),(1,3))
        self.assertEqual(stats["identical_copy_groups"],1)
        self.assertEqual(stats["groups_ok"],0)
        self.assertFalse(stats["all_passed"])
        with self.assertRaises(ValueError):
            summarize(rows[:2])
