"""正式分发的本地登记库。实验程序使用独立编号集合，不会写入本库。"""
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3

from PIL import Image
import numpy as np

from .bch import new_id
from .data import load_rgb, fingerprint


class Registry:
    def __init__(self, directory):
        self.folder = Path(directory)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.path = self.folder / "distribution.sqlite3"
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS records (
              identifier TEXT PRIMARY KEY, source TEXT NOT NULL, recipient TEXT NOT NULL,
              issued_utc TEXT NOT NULL, version TEXT NOT NULL, strength REAL NOT NULL,
              source_sha TEXT NOT NULL, copy_sha TEXT, state TEXT NOT NULL, reason TEXT)""")
            db.commit()

    def issue(self, engine, source, recipient):
        recipient = recipient.strip()
        if not recipient or engine.version.endswith("/in-memory"):
            raise ValueError("分发需要接收方和可追溯的算法版本")
        src = Path(source)
        rgb = load_rgb(src)
        digest = fingerprint(src)
        with closing(sqlite3.connect(self.path)) as db:
            for _ in range(32):
                uid = new_id()
                try:
                    with db:
                        db.execute("INSERT INTO records VALUES (?,?,?,?,?,?,?,NULL,'pending',NULL)",
                                   (uid,src.name,recipient,datetime.now(timezone.utc).isoformat(),
                                    engine.version,engine.strength,digest))
                    break
                except sqlite3.IntegrityError:
                    continue
            else:
                raise RuntimeError("编号分配失败")
            target = self.folder / f"{uid}.png"
            try:
                marked = engine.embed(rgb,uid)
                # 只发布读码成功的副本，失败样本不会留在可分发目录。
                with TemporaryDirectory(dir=self.folder) as staging:
                    temp = Path(staging) / "check.png"
                    Image.fromarray(marked).save(temp,format="PNG")
                    if engine.read(load_rgb(temp)).identifier != uid:
                        raise ValueError("存盘后盲解码失败，禁止分发")
                    checked = temp.read_bytes()
                with target.open("xb") as fp:
                    fp.write(checked)
                with db:
                    db.execute("UPDATE records SET state='active',copy_sha=? WHERE identifier=?",
                               (sha256(checked).hexdigest(),uid))
            except Exception as exc:
                with db:
                    db.execute("UPDATE records SET state='failed',reason=? WHERE identifier=?",
                               (str(exc),uid))
                raise
            return uid,target

    def verify(self, engine, file):
        raw = Path(file).read_bytes()
        with Image.open(BytesIO(raw)) as im:
            result = engine.read(np.array(im.convert("RGB")))
        if result.decoded is None:
            return {"status":"无法确认","reason":"投票平局" if result.ties else "BCH 译码失败"}
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("SELECT * FROM records WHERE identifier=? AND state='active'",
                              (result.identifier,)).fetchall()
        if len(rows)!=1 or not rows[0]["copy_sha"]:
            return {"status":"无法确认","reason":"缺少唯一有效登记记录"}
        record = dict(rows[0])
        same = sha256(raw).hexdigest()==record["copy_sha"]
        return {"status":"副本一致" if same else "编号匹配","review":not same,
                "corrected":result.decoded.corrected,"record":record}
