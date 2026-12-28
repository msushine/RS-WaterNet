"""独立临时库内的界面集成自检。只运行推理，不使用验证、测试图。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from io import BytesIO
from PIL import Image

from .services import WaterService, InputError, SCRATCH, CONDITIONS, digest, fingerprint
from .experiments import results


class DemoChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        SCRATCH.mkdir(parents=True, exist_ok=True)
        cls.tmp = TemporaryDirectory(dir=SCRATCH)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.s = WaterService(Path(cls.tmp.name))
        cls.key = next(iter(cls.s.samples))
        cls.upload = (cls.s.sample(cls.key).read_bytes(), "上传图像.png")

    def test_roundtrip(self):
        s = self.s
        before = fingerprint(s.checkpoint) if s.checkpoint else None
        methods = ("v1", "v1", "v2", "dct") if s.checkpoint else ("dct",)
        self.assertEqual([], s.records())
        ids = set()
        for i, method in enumerate(methods):
            params = dict(method=method, recipient=f"自检单位 {i}", token=f"selftest-test-token-{i}")
            if i % 2:
                params["upload"] = self.upload
            else:
                params["sample"] = self.key
            # 真实模型可能拒绝个别随机编号；仅在明确回读未通过时重试。
            for attempt in range(5):
                try:
                    issue = s.issue(**params)
                except InputError as e:
                    if "阻止分发" not in str(e):
                        raise
                else:
                    break
            else:
                self.fail("连续五次回读失败")
            self.assertEqual(issue, s.issue(**params))
            rec = issue["record"]
            uid = rec["identifier"]
            self.assertNotIn(uid, ids)
            ids.add(uid)
            raw = s.copy(rec)
            self.assertEqual(digest(raw), rec["copy_sha"])
            self.assertEqual(self.upload[0], s.original(rec))
            check = s.verify((raw, "仅改名.jpg"))
            self.assertEqual(check["status"], "副本一致")
            self.assertEqual(check["record"]["identifier"], uid)
            self.assertEqual(len(check["details"][0]["bits"]), 63)
            self.assertGreater(issue["psnr"], 0)
            self.assertLessEqual(issue["ssim"], 1)
            print(method, "通过存盘核验，PSNR", issue["psnr"], "SSIM", issue["ssim"], flush=True)
            if i == 0:
                changed = BytesIO()
                with Image.open(BytesIO(raw)) as im:
                    im.save(changed, format="PNG", compress_level=0)
                self.assertEqual(s.verify((changed.getvalue(), "repack.png"))["status"], "编号匹配")
                for c in CONDITIONS:
                    result, transfer = s.simulate(uid, c)
                    if c == "png":
                        self.assertEqual(raw, transfer)
                    with Image.open(BytesIO(transfer)) as img:
                        self.assertEqual(img.size, (result["width"], result["height"]))
                        self.assertEqual(img.format, "JPEG" if "jpeg" in c else "PNG")
                    answer = s.verify((transfer, "renamed.jpg"), "net" if s.checkpoint else "dct")
                    self.assertEqual(answer.get("record", {}).get("identifier") == uid, result["recovered"])
                    if result["recovered"]:
                        self.assertEqual(answer["status"], "副本一致" if c == "png" else "编号匹配")
                    self.assertEqual(result["ber"], round(100*result["errors"]/63, 3))
                print("已逐项核对 14 种输出格式、尺寸、BER 与盲提取结果。", flush=True)
        self.assertEqual(len(s.records()), len(methods))
        self.assertEqual(s.verify(self.upload)["status"], "无法确认")
        if s.checkpoint:
            self.assertEqual(before, fingerprint(s.checkpoint))

    def test_safeguards(self):
        s = self.s
        n = len(s.records())
        method = "v1" if s.checkpoint else "dct"
        with self.assertRaises(InputError):
            s.verify((b"not an image", "bad.png"))
        with self.assertRaises(InputError):
            s.issue(method, " ", "selftest-test-token-x", self.key)
        with self.assertRaises(InputError):
            s.sample("../data")
        with self.assertRaises(InputError):
            s.records("bad")
        for size, mode in [((128, 128), "RGB"), ((1024, 1024), "RGBA")]:
            buf = BytesIO()
            Image.new(mode, size).save(buf, "PNG")
            with self.assertRaises(InputError):
                s.issue(method, "格式测试", "selftest-test-token-x", upload=(buf.getvalue(), "foo.png"))
        with patch.object(s.engine(method), "read") as read:
            read.return_value.identifier = None
            with self.assertRaisesRegex(InputError, "阻止分发"):
                s.issue(method, "强制回读失败", "selftest-test-token-z", self.key)
        self.assertEqual(n, len(s.records()))
        self.assertEqual(n, len(list(s.registry.folder.glob("*.png"))))

    def test_cpu(self):
        cpu = WaterService(Path(self.tmp.name) / "cpu", cpu=True)
        self.assertEqual(cpu.info()["device"], "cpu")
        self.assertEqual(cpu.verify(self.upload, "net" if cpu.checkpoint else "dct")["status"], "无法确认")
        self.assertEqual(len(cpu.records()), 0)

    def test_lab(self):
        """只读对照，任何结果均不得进入用户分发记录。"""
        import csv
        from io import StringIO
        from .lab import CASES, Lab
        from .reports import export
        from .trace import word

        lab = Lab(self.s)
        before = self.s.records()
        for key in CASES if self.s.checkpoint else ("scale",):
            sample = lab.run(case=key)
            if key == "negative":
                self.assertIsNone(sample["uid"])
                self.assertTrue(all("ber" not in r for r in sample["rows"]))
                with self.assertRaises(InputError):
                    export(self.s, lab, "csv", sample["token"], "", "", "")
                continue
            r = sample["rows"][0]
            self.assertEqual(word(sample["uid"]), r["target"])
            self.assertEqual(len(r["bits"]), 63)
            self.assertEqual(sum(x != y for x,y in zip(r["target"],r["bits"])),r["errors"])
            self.assertEqual(r["fixed"] == r["target"],r["recovered"])
            if key == "repair":
                self.assertTrue(r["recovered"])
                self.assertEqual(r["corrected"],r["errors"])
                self.assertGreater(r["errors"],0)
            if key in ("limit", "scale"):
                self.assertFalse(r["recovered"])

        if not self.s.checkpoint:
            with self.assertRaisesRegex(InputError, "未安装"):
                lab.run(case="clean")
            self.assertEqual(self.s.records(), before)
            return
        result = lab.run(upload=self.upload, condition="gauss5", uid="012345678")
        token = result["token"]
        self.assertEqual([r["method"] for r in result["rows"]], ["v1", "v2", "dct"])
        self.assertTrue(all(r["target"] == word("012345678") for r in result["rows"]))
        _, _, data = export(self.s, lab, "csv", token, "", "", "")
        rows = list(csv.DictReader(StringIO(data.decode("utf-8-sig"))))
        self.assertEqual(len(rows),3)
        self.assertEqual(rows[0]["目标编号"],"012345678")
        with self.assertRaises(InputError):
            lab.run(sample=self.key, upload=self.upload, condition="png")
        with self.assertRaises(InputError):
            lab.run(uid="not-an-id", condition="png")
        with self.assertRaises(InputError):
            lab.asset(token, "../source")
        self.assertEqual(self.s.records(),before)

    def test_study(self):
        data = results()
        for split in ("val", "test"):
            self.assertEqual(3, len(data["groups"][split]))
            for method in data["groups"][split]:
                self.assertEqual(len(method["stats"]), 14)
                self.assertTrue(all(c["n"] == 303 for c in method["stats"].values()))
                self.assertEqual(sum(c["neg_total"] for c in method["stats"].values()), 2828)
        self.assertEqual(data["groups"]["test"][0]["bch"]["jpeg70"]["bch"], 301)


if __name__ == "__main__":
    unittest.main(verbosity=2)
