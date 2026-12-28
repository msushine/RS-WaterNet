"""无训练单元测试。仅用内存合成图和临时目录。"""
import json
from pathlib import Path
import random
import sqlite3
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from rswater import bch
from rswater.data import ROOT, TrainImages, read_index, reserved
from rswater.dct import DCTQIM, nearest
from rswater.engine import Engine, predict
from rswater.evaluate import choose, evaluate
from rswater.metrics import psnr, region_mae, ssim, loss_terms
from rswater.model import RSWaterNet, quantize, texture_std, texture_weight
from rswater.noise import CONDITIONS, distort, NoiseLayer
from rswater.registry import Registry
from rswater.report import texture_comparison
from rswater.training import selection
from rswater.train import check_config


def synthetic():
    y,x = np.indices((1024,1024))
    return np.stack((60+x%128,90+y%76,70+(x+y)%96),axis=-1).astype(np.uint8)


class Coding(unittest.TestCase):
    def test_vector_and_roots(self):
        word = bch.encode("012345678")
        self.assertEqual("".join(map(str,word)),"000000010010001101000101011001111000001111100111000010110111001")
        self.assertEqual(bch.GENERATOR,0x86e8113)
        self.assertEqual(bch._syndromes(bch.as_word(word)),[0]*10)
        self.assertEqual(bch.as_word(word)>>27,0x12345678)
        with self.assertRaises(ValueError):
            bch.encode("ABC")
        with self.assertRaises(ValueError):
            bch.decode([2]*63)

    def test_all_positions(self):
        for pos in range(63):
            bits=bch.encode("000000000")
            bits[pos]^=1
            self.assertEqual(bch.decode(bits),bch.Decoded("000000000",1))

    def test_random_0_to_5(self):
        rng=random.Random(2026)
        for k in range(3000):
            uid=f"{rng.getrandbits(36):09X}"
            bits=bch.encode(uid)
            bits[rng.sample(range(63),k%6)]^=1
            self.assertEqual(bch.decode(bits),bch.Decoded(uid,k%6))

    def test_over_capacity_and_tie(self):
        bits=bch.encode("000000001")
        bits[:6]^=1
        result=bch.decode(bits)
        self.assertIsNone(result)  # 特定 6 错向量可拒识，不代表所有 6 错均如此
        tie=predict(np.zeros(63),True)
        self.assertEqual(tie.ties,63)
        self.assertIsNone(tie.identifier)
        self.assertFalse(tie.bits.any())
        self.assertTrue(predict(np.zeros(63)).bits.all())

    def test_dct(self):
        rgb=synthetic()
        method=DCTQIM(32)
        marked=method.embed(rgb,bch.encode("AB0123000"))
        np.testing.assert_array_equal(marked[-8:,-32:],rgb[-8:,-32:])
        self.assertEqual(predict(method.read(marked),True).identifier,"AB0123000")
        np.testing.assert_array_equal(nearest(np.array([-1.5,-.5,.5,1.5])),[-1,0,1,2])

    def test_data_isolation(self):
        data=read_index()
        self.assertEqual([len(data[k]) for k in ("train","val","test")],[475,101,101])
        self.assertEqual(len(reserved(data)),808)
        with self.assertRaises(ValueError):
            TrainImages(data,[data["test"][0]["file"]])


class Model(unittest.TestCase):
    @torch.inference_mode()
    def test_forward_and_mapping(self):
        net=RSWaterNet().eval()
        self.assertEqual(sum(p.numel() for p in net.parameters()),1237578)
        x=torch.ones(1,3,256,256)*.5
        bits=torch.zeros(1,63)
        self.assertEqual(net.encoder.message(bits).shape,(1,8,64,64))
        self.assertFalse(torch.equal(net.encoder.message(bits),net.encoder.message(1-bits)))
        y,logits=net(x,bits)
        self.assertEqual(tuple(logits.shape),(1,63))
        self.assertTrue((y-x).abs().max()<=8.5/255)
        torch.testing.assert_close(y*255,(y*255).round())

    @torch.inference_mode()
    def test_quality_and_loss(self):
        rgb=torch.zeros(2,3,32,32)
        self.assertTrue(torch.isinf(psnr(rgb,rgb)).all())
        torch.testing.assert_close(ssim(rgb,rgb),torch.ones(2))
        torch.testing.assert_close(psnr(rgb,rgb+.1),torch.full((2,),20.))
        torch.testing.assert_close(ssim(rgb,rgb+.1),torch.full((2,),.0001/.0101),atol=1e-5,rtol=1e-5)
        for stage in "ABC":
            x=torch.zeros(2,63)
            loss,msg,mse,structural=loss_terms(x,x,rgb,rgb+.1,stage)
            expected=msg+(100 if stage=="A" else 400)*mse+(.0 if stage=="A" else .5)*structural
            torch.testing.assert_close(loss,expected)

    def test_texture(self):
        t=torch.tensor([0.,3.,10.5,18.,200.])
        torch.testing.assert_close(texture_weight(t),torch.tensor([.5,.5,.75,1.,1.]))
        x=torch.zeros(1,3,40,40)
        x[:,:,:,20:]=1
        st=texture_std(x)
        self.assertEqual(st[0,0,10,1].item(),0)
        self.assertGreater(st[0,0,10,20].item(),120)
        low,high=region_mae(x,1-x)
        self.assertEqual(low.item(),255)
        self.assertEqual(high.item(),255)

    def test_codec_paths(self):
        x=torch.rand(1,3,32,48,requires_grad=True)
        layer=NoiseLayer()
        self.assertFalse(layer(x,"jpeg",70).requires_grad)
        for name,p in [("diffjpeg",70),("scale",.75),("gaussian",4),("clean",0)]:
            y=layer(x,name,p)
            self.assertTrue(y.requires_grad)
            self.assertTrue((y>=0).all() and (y<=1).all())
        self.assertTrue(quantize(x).requires_grad)
        rgb=np.full((32,32,3),128,dtype=np.uint8)
        self.assertEqual(len(CONDITIONS),14)
        for name in CONDITIONS:
            np.testing.assert_array_equal(distort(rgb,name,73),distort(rgb,name,73))


class Workflow(unittest.TestCase):
    def test_config_and_selection(self):
        cfg=json.loads((ROOT/"configs"/"train.json").read_text())
        check_config({**cfg,"device":"cpu"})
        hit=dict(psnr=38,ssim=.98,recovery=.98,ber=.009,jpeg70=.90)
        miss=dict(psnr=37,ssim=.98,recovery=1.,ber=0.,jpeg70=1.)
        self.assertGreater(selection("C",hit),selection("C",miss))
        self.assertIsNone(choose([{"psnr":38.0}]))
        self.assertEqual(choose([dict(psnr=40,jpeg70=.85,strength=s) for s in (8,6)])["strength"],6)
        v=dict(split="val",full=True,weights="same",index="same",passed=True,
               quality=dict(psnr=40,smooth=1,smooth_images=40),conditions={"jpeg70":{"recovery":.95}})
        a,b=dict(v,method="v1"),dict(v,method="v2",quality=dict(psnr=40.1,smooth=.8,smooth_images=40))
        self.assertEqual(texture_comparison(a,b)["selection"],"v2")
        b["quality"]["smooth_images"]=12
        self.assertFalse(texture_comparison(a,b)["evidence_sufficient"])

    def test_registry(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"work") as temp:
            folder=Path(temp)
            path=folder/"input.png"
            Image.fromarray(synthetic()).save(path)
            reg=Registry(folder/"registry")
            engine=Engine("dct",32)
            self.assertEqual(reg.verify(engine,path)["status"],"无法确认")
            uid,copy=reg.issue(engine,path,"内部测试")
            self.assertEqual(reg.verify(engine,copy)["status"],"副本一致")
            with Image.open(copy) as img:
                img.save(folder/"another.png",compress_level=0)
            hit=reg.verify(engine,folder/"another.png")
            self.assertEqual(hit["status"],"编号匹配")
            self.assertTrue(hit["review"])
            self.assertEqual(hit["record"]["identifier"],uid)
            engine.read=lambda rgb:predict(np.zeros(63),True)
            with self.assertRaises(ValueError):
                reg.issue(engine,path,"失败样例")
            self.assertEqual(list(reg.folder.glob("*.png")),[copy])
            db=sqlite3.connect(reg.path)
            try:
                self.assertEqual(db.execute("SELECT count(*) FROM records WHERE state='failed'").fetchone()[0],1)
            finally:
                db.close()

    def test_synthetic_protocol(self):
        with tempfile.TemporaryDirectory(dir=ROOT/"work") as temp:
            folder=Path(temp)
            Image.fromarray(synthetic()).save(folder/"only.png")
            data=dict(root=temp,val=[dict(file="only.png",date="synthetic",ids=["012345678","0ACDC0123","ABCDEF012"],unknown="00000ABCD")])
            result=evaluate(Engine("dct",32),data,"val",folder/"result")
            self.assertEqual(result["queries"],70)
            self.assertEqual(result["conditions"]["png"]["correct"],3)
            for r in result["conditions"].values():
                self.assertEqual(r["n"],r["correct"]+r["wrong"]+r["rejected"])
                self.assertEqual((r["bits"],r["original"]["n"],r["unknown"]["n"]),(189,1,1))


if __name__=="__main__":
    unittest.main()
