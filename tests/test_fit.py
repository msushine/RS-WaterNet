"""正式方案回归。只检查计划、合成输入和模拟的轮末状态，不更新模型。"""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from itertools import islice
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from rswater.curriculum import Curriculum, FitSchedule, gradient_stats, initialize_model
from rswater.data import ROOT, read_index, reserved
from rswater.metrics import loss_terms
from rswater.model import RSWaterNet
from rswater.precheck import probe_plan
from rswater.train import fit, load_config
from rswater.training import batches, fit_ids, updates_per_epoch


class FitTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(ROOT/"configs/train.json","fit")
        cls.data = read_index()

    def test_initialization_and_first_800_settings_match_precheck(self):
        plan = load_config(ROOT/"configs/train.json","precheck")["precheck_plan"]
        with torch.random.fork_rng(devices=[]):
            def initial(p):
                torch.manual_seed(self.cfg["seed"])
                model = RSWaterNet()
                initialize_model(model,p)
                return model.state_dict()
            pre, formal = initial(plan), initial(self.cfg["fit_plan"])
            self.assertEqual(set(pre),set(formal))
            for name in pre:
                self.assertTrue(torch.equal(pre[name],formal[name]),name)
        c = Curriculum(plan,self.cfg["strength"])
        for stage,count in (("A",200),("B",600)):
            formal = FitSchedule(self.cfg,stage)
            for _ in range(count):
                self.assertEqual(formal.current(),c.current())
                self.assertFalse(formal.summary()["eligible"])
                formal.advance(.1)
                c.advance(.1)
            self.assertTrue(formal.summary()["eligible"])
        self.assertEqual(c.status,"completed")

    def test_skipped_updates_and_ber_windows(self):
        warm = FitSchedule(self.cfg,"A",200)
        for x in [.30]*20+[.0]*20:
            warm.advance(x)
        self.assertFalse(warm.summary()["eligible"])
        warm.advance(0,skipped=True)
        for _ in range(39):
            warm.advance(.10)
        self.assertFalse(warm.summary()["eligible"])
        warm.advance(.10)
        self.assertTrue(warm.summary()["eligible"])
        ramp = FitSchedule(self.cfg,"B",399)
        before = ramp.current()
        ramp.advance(0,skipped=True)
        self.assertEqual(before,ramp.current())
        self.assertEqual(ramp.summary()["skipped_amp_steps"],1)
        ramp.advance(0)
        self.assertEqual(ramp.phase,"final")
        self.assertFalse(ramp.summary()["eligible"])

    def test_stage_weights_and_jpeg_only_loss(self):
        x = torch.zeros(1,3,16,16)
        z = torch.zeros(1,63)
        for stage,done,mw,sw in (("A",100,0,0),("B",299,50,0),("B",599,100,0),
                                 ("C",99,250,.25),("C",199,400,.5),("C",500,400,.5)):
            s = FitSchedule(self.cfg,stage,done).current()
            self.assertEqual((s.mse_weight,s.ssim_weight),(mw,sw))
            loss,msg,mse,struct = loss_terms(z,z,x,x+.1,stage,settings=s)
            torch.testing.assert_close(loss,msg+mw*mse+sw*struct)
            self.assertEqual(struct.item()>0,sw>0)
        loss,msg,_,_ = loss_terms(z,z,x,x+.1,"C",settings=s,decoder_only=True)
        torch.testing.assert_close(loss,msg)
        model = RSWaterNet()
        head = model.decoder.net[-1]
        head.weight.grad = torch.ones_like(head.weight)
        vals = gradient_stats(model,5.)
        self.assertGreater(vals["grad_decoder"],5.)
        self.assertLessEqual(head.weight.grad.norm().item(),5.001)
        self.assertEqual(vals["grad_message"],0.)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))

    def test_paired_samples_low_memory_tail_and_replay(self):
        data = self.data
        def samples(cfg):
            streamed = []
            group = []
            weight = 0.
            updates = 0
            with patch("rswater.training.TrainImages.__getitem__",lambda obj,i: torch.tensor(i)):
                for x,ids,names,fraction,update in batches(data,dict(cfg,device="cpu"),"B",2):
                    group.extend(zip(x.tolist(),names,ids))
                    weight += fraction
                    if update:
                        self.assertEqual(weight,1.)
                        self.assertEqual(len(group),2 if updates==237 else 4)
                        for i in range(0,len(group),2):
                            self.assertEqual(group[i][:2],group[i+1][:2])
                        streamed.extend(group)
                        updates += 1
                        group,weight = [],0.
            self.assertEqual(updates,updates_per_epoch(data))
            self.assertFalse(group)
            return streamed
        standard = samples(self.cfg)
        low = load_config(ROOT/"configs/low-memory.json","fit")
        self.assertEqual(samples(low),standard)
        self.assertEqual(samples(self.cfg),standard)
        self.assertEqual(Counter(t[1] for t in standard),Counter({r["file"]:2 for r in data["train"]}))
        ids = {t[2] for t in standard}
        self.assertEqual(len(ids),950)
        held = reserved(data).union(*probe_plan(data,self.cfg["seed"]).values())
        for stage,epoch in (("A",15),("B",1),("C",1)):
            held.update(islice(fit_ids(data,self.cfg,stage,epoch),950))
        self.assertTrue(ids.isdisjoint(held))

    def test_fit_resume_mid_transition_and_select(self):
        # 用已知的训练计数和验证分数模拟一次中断，检查保存、重载和跨阶段进度。
        cfg = dict(self.cfg,epochs=dict(A=4,B=4,C=2))
        model = torch.nn.Linear(2,1)
        seen = []
        def fake_epoch(data,stage,epoch,log,*,start_updates):
            if (stage,epoch)==("B",2) and len(seen)==3:
                seen.append("interrupt")
                raise InterruptedError
            seen.append((stage,epoch,start_updates))
            schedule = FitSchedule(cfg,stage,start_updates)
            for _ in range(238):
                schedule.advance(.01)
            return schedule.summary()
        def fake_val(model,data,stage,cfg,folder,epoch):
            return dict(ber=.01,recovery=1.,strength=32 if stage=="A" else 8,
                        psnr=40.,ssim=.99,jpeg70=.8 if epoch==1 else .9)
        trainer = SimpleNamespace(model=model,opt=torch.optim.AdamW(model.parameters()),
                                  scaler=torch.amp.GradScaler("cuda",enabled=False),epoch=fake_epoch)
        with TemporaryDirectory(dir=ROOT/"work") as tmp, redirect_stdout(StringIO()), \
                patch("rswater.train.validate",fake_val),patch.object(trainer.opt,"step",side_effect=AssertionError):
            folder = Path(tmp)
            def read(name):
                return torch.load(folder/name,map_location="cpu",weights_only=True)
            with self.assertRaises(InterruptedError):
                fit(trainer,self.data,cfg,folder,None)
            state = read("last.pt")
            self.assertEqual((state["stage"],state["epoch"],state["stage_updates"]),("B",2,238))
            self.assertFalse((folder/"best-B.pt").exists())
            with self.assertRaises(ValueError):
                fit(trainer,self.data,dict(cfg,strength=7),folder,state)
            fit(trainer,self.data,cfg,folder,state)
            self.assertEqual(seen,[("A",1,0),("A",2,238),("B",1,0),"interrupt",
                                   ("B",2,238),("B",3,476),("C",1,0),("C",2,238)])
            self.assertEqual(read("best-B.pt")["epoch"],3)
            self.assertEqual(read("best-C.pt")["epoch"],2)
            self.assertEqual(json.loads((folder/"status.json").read_text())["status"],"selected")
            with self.assertRaises(ValueError):
                fit(trainer,self.data,cfg,folder,read("last.pt"))
