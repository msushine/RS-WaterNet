"""公开版冒烟测试，不需要遥感数据或模型，不调用训练与正式评估。"""
from hashlib import sha256
from io import BytesIO, StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import model, release
from ui import services
from ui.experiments import results
from ui.lab import Lab


class PortableTests(unittest.TestCase):
    def setUp(self):
        services.SCRATCH.mkdir(exist_ok=True, parents=True)
        tmp = TemporaryDirectory(dir=services.SCRATCH)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def test_install_rejects_wrong_content(self):
        target = self.tmp / "weights.pt"
        data = b"sample"
        digest = sha256(data).hexdigest()
        with patch.dict(model.MANIFEST, {"bytes": len(data), "sha256": digest}):
            for wrong in (b"", data[:-1], data+b"!", b"broken"):
                with self.assertRaises(ValueError):
                    model.install(BytesIO(wrong), target)
                self.assertEqual([], list(self.tmp.iterdir()))
            self.assertEqual(model.install(BytesIO(data), target), target)
            target.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                model.install(BytesIO(data), target)
            self.assertEqual(target.read_bytes(), b"broken")

    def test_explicit_bad_checkpoint_cannot_fall_back(self):
        bad = self.tmp / "bad.pt"
        bad.write_bytes(b"bad")
        with patch.dict(os.environ, RSW_CHECKPOINT=str(bad)):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model.locate()

    def test_explicit_download_only_over_https(self):
        for value in ("file:///tmp/weights", "http://example.org", "https://user@example.org"):
            with self.assertRaises(ValueError):
                model.check_url(value)
        model.check_url("https://example.org/weights.pt")

    def test_mock_release_download(self):
        data = b"test release"
        dest = self.tmp / "downloaded.pt"
        url = "https://example.org/releases/weights.pt"
        with (patch.object(model, "PUBLIC", dest),
              patch.dict(model.MANIFEST, {"bytes": len(data), "sha256": sha256(data).hexdigest()}),
              patch.object(model, "build_opener") as opener,
              patch("sys.argv", ["model", "fetch", url]),
              patch("sys.stdout", new_callable=StringIO),
              patch("sys.stderr", new_callable=StringIO) as progress):
            opener.return_value.open.return_value = BytesIO(data)
            model.main()
            opener.return_value.open.assert_called_once_with(url, timeout=30)
            self.assertEqual(dest.read_bytes(), data)
            self.assertIn("100.0%", progress.getvalue())

    def test_invalid_index_cannot_supply_arbitrary_files(self):
        invalid = self.tmp / "split.json"
        invalid.write_text('{"train": [{"file": "../private.png"}]}', encoding="utf-8")
        with (patch.object(services, "locate", return_value=None),
              patch.dict(os.environ, RSW_INDEX=str(invalid)),
              self.assertRaises((KeyError, ValueError))):
            services.WaterService(self.tmp / "invalid", cpu=True)

    def test_without_private_resources(self):
        with (patch.object(services, "locate", return_value=None),
              patch.object(services, "DEFAULT_INDEX", self.tmp / "absent"),
              patch.object(services, "SCRATCH", self.tmp),
              patch.dict(os.environ, RSW_INDEX="")):
            s = services.WaterService(self.tmp / "demo", cpu=True)
            self.assertEqual(s.info()["methods"], {"dct": 19})
            self.assertFalse(s.info()["neural"])
            self.assertEqual(s.sample("synthetic").name, "synthetic.png")
            self.assertEqual(s.records(), [])
            with self.assertRaises(services.InputError):
                s.engine("v1")
            with self.assertRaises(services.InputError):
                s.engine("v2")
            with self.assertRaises(services.InputError):
                s.sample("../manifest.json")
            row = Lab(s).run(case="scale")["rows"][0]
            self.assertEqual((row["method"], row["width"]), ("dct", 512))
            self.assertEqual(s.records(), [])

    def test_results_and_public_source(self):
        release.check_reports()
        with patch("ui.experiments.REPORT", release.REPORT):
            groups = results()["groups"]
        self.assertEqual(groups["test"][0]["stats"]["jpeg70"]["correct"], 301)
        files = list(release.file_list())
        self.assertEqual(len(set(files)), len(files))
        for path in files:
            self.assertNotIn(path.parts[0], {"data", "work", "runs", "dist", ".git"})
            self.assertNotIn(path.suffix, {".pt", ".sqlite3", ".jpg", ".log"})
            if path.suffix == ".png":
                self.assertIn(path.name, release.PLOTS)
            self.assertTrue(release.public_bytes(path))
        self.assertIn(b'SOURCE = ROOT / "data" / "images"', release.public_bytes(Path("rswater/data.py")))


if __name__ == "__main__":
    unittest.main()
