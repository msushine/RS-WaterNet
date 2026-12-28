"""实验流水线只在临时目录里处理构造的统计、数组和假推理。"""
from contextlib import redirect_stdout, redirect_stderr
import csv
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PIL import Image

from rswater.artifacts import write_json
from rswater.data import ROOT
from rswater.evaluate import load
from rswater.noise import CONDITIONS
from rswater.report import summarize
from rswater.study.__main__ import parse
from rswater.study.pipeline import Pipeline
from rswater.study.protocol import bch_rows, calibrate, nearest, validate_result
from rswater.study.output import differences, export
from rswater.study.figures import setup

META=dict(device="cpu",index="fake-index",weights="fake-weights",checkpoint="fake.pt",
          counts={"val":1,"test":1})
DATA={"val":[{"file":"synthetic.png","ids":["000000004","000000005","000000006"]}],"root":"."}


def fake_stats(method,s,split="val",full=True):
    rows=[]
    for j,c in enumerate(CONDITIONS if full else ("png","jpeg70")):
        for i in range(3):
            miss=i==2 and (j+(method=="dct"))%3==1
            decoded=None if miss else str(i)
            rows.append(dict(file="synthetic.png",date="sim",kind="positive",condition=c,uid=str(i),
                             match=decoded,direct=None if i>0 else str(i),decoded=decoded,
                             bit_errors=7 if miss else i,ties=0,decode_ms=2))
        if full:
            for kind in ("original","unknown"):
                rows.append(dict(file="synthetic.png",date="sim",kind=kind,condition=c,match=None))
    # 参考 44 dB，V2 在 9 匹配，DCT 在 20 匹配。
    psnr={"dct":49-s/4,"v1":52-s,"v2":53-s}[method]
    images=[dict(file="synthetic.png",date="sim",psnr=psnr,ssim=.99,smooth=.5,
                 textured=1.,encode_ms=3.)]*3
    r=summarize(rows,images,full)
    return dict(r,method=method,strength=s,split=split,full=full,index=META["index"],
                weights="1" if method=="dct" else META["weights"],queries=len(rows))


class FakeEngine:
    def __init__(self,method,strength,checkpoint,device):
        self.method,self.strength,self.device,self.version=method,strength,device,"fake"
    def embed(self,src,uid):
        delta={"v1":4,"v2":2,"dct":3}[self.method]
        return (src.astype(int)+delta).clip(0,255).astype("uint8")


def fake_evaluate(engine,data,split,folder,full=True):
    r=fake_stats(engine.method,engine.strength,split,full)
    folder.mkdir()
    write_json(folder/"summary.json",r)
    return r


def fake_latency(engine,data,folder):
    write_json(folder/"latency.json",dict(warmup=10,n=50,encode_median_p95=[2.,3.],
                                          decode_median_p95=[1.,2.]))


def simulate(folder,open_test=True):
    write_json(folder/"manifest.json",META)
    sample=np.indices((512,512)).sum(axis=0).astype("uint8")
    sample=np.stack([sample,sample//2,sample//3],axis=2)
    with patch("rswater.study.pipeline.existing",return_value=None), \
            patch("rswater.study.pipeline.Engine",FakeEngine), \
            patch("rswater.study.pipeline.load_rgb",return_value=sample), \
            patch("rswater.study.pipeline.latency",fake_latency), \
            patch("rswater.study.pipeline.evaluate",side_effect=fake_evaluate) as calls:
        flow=Pipeline(folder,DATA,META,{})
        flow.run("fixed")
        initial=calls.call_count
        flow=Pipeline(folder,DATA,META,{})
        flow.run("scan")
        flow.run()
        validation=[c.args for c in calls.call_args_list]
        if open_test:
            flow.test(True)
        return initial,validation


class StudyTests(TestCase):
    def test_selection_missing_target_and_no_test_selection(self):
        def measure(m,s):
            r=fake_stats(m,s)
            r["quality"]["psnr"]=47.
            return r
        result=calibrate("dct",measure,44.)
        self.assertIsNone(result["matched"])
        self.assertIsNone(result["selected40"])
        self.assertIsNone(nearest([{"psnr":40.21,"strength":8}],40))
        with self.assertRaises(ValueError):
            calibrate("v1",lambda m,s:fake_stats(m,s,"test"),44.)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse(["test"])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            parse(["run","--name","../fake"])

    def test_direct_and_bch_counts_and_splits(self):
        r=fake_stats("v1",8)
        b=list(bch_rows(r))
        self.assertEqual(len(b),14)
        self.assertEqual((b[0]["direct"],b[0]["bch"]),(1,3))
        self.assertAlmostEqual(b[0]["delta_pp"],200/3)
        dct=fake_stats("dct",20)
        delta=list(differences({"groups":{"matched":{"v1":r,"dct":dct}}},{}))
        self.assertEqual(len(delta),14)
        self.assertEqual(delta[0]["恢复份数差"],-1)
        self.assertAlmostEqual(delta[0]["恢复率差_百分点"],-100/3)
        for bad in (dict(weights="wrong"),dict(split="test"),dict(index="new"),dict(queries=1)):
            with self.assertRaises(ValueError):
                validate_result(dict(r,**bad),"v1",8,"val",True,META)

    def test_retry_after_interruption_and_hash_check(self):
        with TemporaryDirectory(dir=ROOT/"work") as tmp,redirect_stdout(StringIO()):
            flow=Pipeline(Path(tmp),DATA,META,{})
            def failed(out):
                write_json(out/"summary.json",{"partial":1})
                raise InterruptedError
            def succeed(out):
                write_json(out/"summary.json",{"complete":1})
                return out/"summary.json"
            with self.assertRaises(InterruptedError):
                flow.job("retry",failed)
            self.assertEqual(flow.job("retry",succeed),{"complete":1})
            self.assertEqual(flow.job("retry",failed),{"complete":1})
            job=Path(tmp)/"jobs/retry"
            write_json(job/load(job/"done.json")["path"],{})
            with self.assertRaises(ValueError):
                flow.job("retry",succeed)

    def test_mock_pipeline_and_reports(self):
        os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"work/mpl-cache"))
        setup()
        with TemporaryDirectory(dir=ROOT/"work") as tmp,redirect_stdout(StringIO()):
            folder=Path(tmp)
            initial,validation=simulate(folder)
            self.assertEqual(initial,2)
            self.assertTrue(all(c[2]=="val" for c in validation))
            fixed=[c for c in validation if c[0].method in ("v1","v2") and c[0].strength==8]
            self.assertEqual(len(fixed),2)
            choice=load(folder/"choices.json")
            self.assertEqual(choice["matched"],dict(v1=8,v2=9,dct=20))
            self.assertEqual(set(choice["band40"]),{"dct","v1"})
            b=load(folder/"validation.json")
            self.assertFalse(b["texture"]["matched"]["evidence_sufficient"])
            self.assertEqual(set(load(folder/"test.json")),set(choice["matched"]))
            with patch("rswater.study.pipeline.Engine",side_effect=AssertionError):
                export(folder)
            dest=folder/"report"
            for file in ("overview","conditions","bch","sweep","latency","by_day","differences"):
                self.assertTrue((dest/f"{file}.csv").read_bytes().startswith(b"\xef\xbb\xbf"))
            with (dest/"conditions.csv").open(encoding="utf-8-sig") as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len([r for r in rows if r["集合"]=="test"]),42)
            self.assertIn("独立测试",(dest/"index.html").read_text(encoding="utf-8"))
            self.assertEqual(len(list(dest.glob("*.png"))),9)
            for image in dest.glob("*.png"):
                with Image.open(image) as im:
                    self.assertGreater(im.width,1000)
                    im.verify()
            flow=Pipeline(folder,DATA,META,{})
            with self.assertRaises(ValueError):
                flow.test(False)
            write_json(folder/"validation.json",{})
            with self.assertRaises(ValueError):
                flow.test(True)
            with self.assertRaises(ValueError):
                export(folder)

    def test_no_implicit_open_and_partial_report(self):
        with TemporaryDirectory(dir=ROOT/"work") as tmp,redirect_stdout(StringIO()):
            folder=Path(tmp)
            write_json(folder/"manifest.json",META)
            write_json(folder/"fixed.json",{m:fake_stats(m,8) for m in ("v1","v2")})
            with patch("rswater.study.output.render"),patch("rswater.study.pipeline.Engine",side_effect=AssertionError):
                export(folder)
                self.assertNotIn("独立测试",(folder/"report/index.html").read_text(encoding="utf-8"))
            flow=Pipeline(folder,DATA,META,{})
            with self.assertRaises(ValueError):
                flow.test(True)
            flow.split="test"
            flow.permitted={"dct":20}
            for args in (("v1",8,True),("dct",22,True),("dct",20,False)):
                with self.assertRaises(ValueError):
                    flow.measure(*args)

