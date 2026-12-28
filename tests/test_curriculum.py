"""分阶段预检回归检查。只测试计划、前向和梯度，不调用训练入口或更新参数。"""
import json
from unittest import TestCase

import torch
from torch.nn import functional as F

from rswater.curriculum import Curriculum, gradient_stats, initialize_precheck
from rswater.data import ROOT, read_index, reserved
from rswater.metrics import loss_terms
from rswater.model import RSWaterNet
from rswater.precheck import probe_plan, precheck_batches
from rswater.train import load_config
from unittest.mock import patch


PLAN = ROOT/"configs/precheck.json"


class ScheduleTests(TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT/"configs/train.json","precheck",PLAN)
        self.plan = self.cfg["precheck_plan"]

    def test_early_pass_and_transition(self):
        c = Curriculum(self.plan,8.)
        self.assertEqual(c.limit,1600)
        self.assertEqual(c.limit,self.cfg["precheck_steps"])
        for _ in range(200):
            current = c.current()
            self.assertTrue(current.small)
            self.assertEqual((current.strength,current.quantization,current.mse_weight),(32.,0.,0.))
            c.advance(.10)
        for i in range(1,401):
            t = c.current()
            self.assertEqual(t.phase,"transition")
            self.assertAlmostEqual(t.quantization,min(1.,i/200))
            self.assertAlmostEqual(t.mse_weight,max(0.,(i-200)/2))
            self.assertAlmostEqual(t.strength,32-24*i/400)
            c.advance(.10)
        for i in range(200):
            t = c.current()
            self.assertEqual(t.phase,"final")
            self.assertEqual((t.strength,t.quantization,t.mse_weight),(8.,1.,100.))
            c.advance(.04)
        self.assertEqual(c.status,"completed")
        self.assertEqual(c.counts,{"message":200,"transition":400,"final":200})

    def test_plateau_and_last_window(self):
        c = Curriculum(self.plan,8.)
        for _ in range(1000):
            c.advance(.50)
        self.assertEqual(c.status,"warmup_not_met")
        self.assertEqual(c.counts["transition"],0)
        with self.assertRaises(RuntimeError):
            c.current()
        c = Curriculum(self.plan,8.)
        for i in range(1000):
            c.advance(.50 if i < 960 else .15)
        self.assertEqual(c.phase,"transition")

    def test_windows_are_disjoint_and_skip_resets_streak(self):
        c = Curriculum(self.plan,8.)
        for i in range(220):
            c.advance(.10, skipped=(i==190))
        self.assertEqual(c.phase,"message")
        self.assertEqual(c.skipped,1)
        for _ in range(20):
            c.advance(.15)
        self.assertEqual(c.phase,"transition")

    def test_formal_config_independent_from_precheck_plan(self):
        for path in ("train.json","low-memory.json"):
            base = ROOT/"configs"/path
            for mode in ("fit","benchmark"):
                cfg = load_config(base,mode,PLAN)
                self.assertEqual(cfg,load_config(base,mode))
                self.assertNotIn("warmup_max",cfg.pop("fit_plan"))
                self.assertEqual(cfg,json.loads(base.read_text()))
            low = load_config(base,"precheck",PLAN)
            self.assertEqual(low["precheck_steps"],1600)
        for field,value in (("max_ber",.51),("window",0),("start_strength",6),
                            ("warmup_min",10),("transition_steps",-1)):
            with self.assertRaises(ValueError):
                Curriculum(dict(self.plan,**{field:value}),8.)

    def test_long_run_excludes_all_probe_ids(self):
        data = read_index()
        held = reserved(data).union(*probe_plan(data,self.cfg["seed"]).values())
        used = []
        with patch("rswater.precheck.TrainImages.__getitem__", lambda obj,i:torch.tensor(i)):
            for _,ids,_,_,_ in precheck_batches(data,self.cfg,self.cfg["precheck_steps"]):
                used.extend(ids)
        self.assertEqual(len(set(used)),6400)
        self.assertFalse(held.intersection(used))

    def test_stage_objective(self):
        x = torch.zeros(2,3,16,16)
        marked = x+.1
        bits = torch.zeros(2,63)
        logits = torch.ones_like(bits)
        bce = F.binary_cross_entropy_with_logits(logits,bits)
        for weight in (0.,50.,100.):
            loss,*_ = loss_terms(logits,bits,x,marked,"precheck",precheck_weight=weight)
            torch.testing.assert_close(loss,bce+.01*weight)
        with self.assertRaises(ValueError):
            loss_terms(logits,bits,x,marked,"precheck")

    def test_initialization_and_gradient_without_update(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            model = RSWaterNet()
            initialize_precheck(model,self.plan)
            self.assertEqual(sum(a.numel() for a in model.parameters()),1237578)
            self.assertNotEqual(model.encoder.message.fc.weight.data_ptr(),model.decoder.net[-1].weight.data_ptr())
            base = RSWaterNet()
            base.load_state_dict(model.state_dict(),strict=True)
            model.eval()
            x = torch.full((2,3,256,256),.5)
            bits = torch.randint(0,2,(2,63)).float()
            c = Curriculum(self.plan,8.)
            y = c.current().embed(model,x,bits)
            self.assertFalse(torch.equal(y[0],y[1]))
            z = model.decoder(y)
            loss = loss_terms(z,bits,x,y,"precheck",precheck_weight=0)[0]
            versions = [p._version for p in model.parameters()]
            grads = torch.autograd.grad(loss,tuple(model.parameters()))
            for p,g in zip(model.parameters(),grads):
                p.grad = g
            stats = gradient_stats(model,5.)
            self.assertTrue(all(0 < v < float("inf") for v in stats.values()))
            self.assertEqual(versions,[p._version for p in model.parameters()])
            with torch.no_grad():
                c.phase = "transition"
                c.counts["transition"] = 99
                mid = c.current().embed(model,x,bits)
                expected = model.embed_float(x,bits,26)
                q = model.embed(x,bits,26)
                torch.testing.assert_close(mid,.5*(expected+q))
                c.phase = "final"
                torch.testing.assert_close(c.current().embed(model,x,bits),base.embed(x,bits,8))
