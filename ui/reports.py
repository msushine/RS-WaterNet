"""只读导出。仅接受副本键或临时实验键，结果由服务端读取。"""
import csv
from datetime import datetime
from io import BytesIO, StringIO
import os

from PIL import Image
from .services import CONDITIONS, LABELS, SCRATCH, InputError
from .lab import NAMES

LABEL = dict(zip(CONDITIONS, LABELS, strict=True))
INK, MUTED, TEAL, ORANGE = "#102f46", "#516f81", "#058979", "#b35623"


def collect(service, lab, token, uid, fields, selected):
    if token:
        if token not in lab.snapshots:
            raise InputError("演示结果已释放，请重新运行。")
        item = lab.snapshots[token]
        selected, uid = item["condition"], item["uid"]
        if not selected:
            raise InputError("无水印负例没有目标码字。")
        rows = [dict(r, condition=selected) for r in item["rows"]]
        first = rows[0]["method"]
        pictures = [lab.asset(token, key) for key in ("original", first, first+"-out")]
        kind = "三算法对比" if len(rows)>1 else "内置案例"
    else:
        rec = service.records(uid)
        keys = fields.split(",")
        if not keys or any(k not in CONDITIONS for k in keys):
            raise InputError("请先完成至少一项失真测试。")
        if selected not in keys:
            selected = keys[0]
        name = rec["version"].split("/")[0].split("-")[0]
        rows = [dict(service.simulate(uid, c)[0], method=name, label=NAMES[name], strength=rec["strength"])
                for c in CONDITIONS if c in keys]
        try:
            src = service.preview(rec)
        except InputError:
            src = None
        pictures = [src, service.copy(rec), service.simulate(uid, selected)[1]]
        kind = "登记副本"
    return uid, selected, rows, pictures, kind


def csv_bytes(uid, rows, kind):
    buf = StringIO(newline="")
    writer = csv.writer(buf)
    writer.writerow(["来源","目标编号","算法","强度或步长","条件","宽","高","纠错前误码数","BER (%)","BCH 纠错位数",
                     "译出编号","恢复结果","目标码字","预测码字","译码后码字","PSNR (dB)","SSIM","嵌入 (ms)","提取 (ms)","设备"])
    for r in rows:
        writer.writerow([kind,uid,r["label"],r["strength"],LABEL[r["condition"]],r["width"],r["height"],r["errors"],
                         r["ber"],r["corrected"],r["identifier"],"成功" if r["recovered"] else "未恢复",
                         r["target"],r["bits"],r["fixed"],r.get("psnr"),r.get("ssim"),r.get("encode_ms"),
                         r.get("decode_ms"),r.get("device")])
    return buf.getvalue().encode("utf-8-sig")


def export(service, lab, fmt, token, uid, fields, selected):
    if fmt not in ("csv", "pdf", "chart", "images"):
        raise InputError("不支持的报告类型。")
    uid, selected, rows, pics, kind = collect(service, lab, token, uid, fields, selected)
    stem = f"RS-WaterNet-{uid}-{selected}"
    if fmt == "csv":
        return stem+".csv", "text/csv; charset=utf-8", csv_bytes(uid, rows, kind)
    os.environ.setdefault("MPLCONFIGDIR", str(SCRATCH / "mpl"))
    try:
        import matplotlib as mpl
        from matplotlib import font_manager
        from matplotlib.figure import Figure
        from matplotlib.patches import Rectangle
    except ImportError as exc:
        raise InputError("图文导出需要 Matplotlib，仍可导出 CSV。") from exc
    families = {f.name for f in font_manager.fontManager.ttflist}
    font = next((n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans CN",
                              "PingFang SC", "WenQuanYi Micro Hei", "DengXian") if n in families), None)
    if not font:
        raise InputError("需要中文字体，例如微软雅黑或 Noto Sans CJK SC。")
    multi = kind == "三算法对比"
    pdf = fmt == "pdf"
    w, h = (595,842) if pdf else (870, 370 if fmt == "images" else 150+len(rows)*29)
    with mpl.rc_context({"pdf.fonttype":42, "font.family":font, "axes.unicode_minus":False}):
        fig = Figure(figsize=(w/72,h/72), facecolor="white")
        def text(x, y, s, size=10, color=INK, bold=False, align="left"):
            fig.text(x/w,1-y/h,str(s),ha=align,va="center",fontsize=size,color=color,
                     fontweight="bold" if bold else "normal", parse_math=False)
        def rect(x,y,width,height,color):
            fig.add_artist(Rectangle((x/w,1-(y+height)/h),width/w,height/h,transform=fig.transFigure,
                                     color=color,linewidth=0,zorder=-1))
        rect(0,0,w,67,INK)
        rect(0,67,w,3,"#12b9a8")
        text(28,23,"RS-WaterNet   /   单图鲁棒性测试",16,"white",True)
        text(28,48,f"{kind}    ·    编号 {uid}    ·    {LABEL[selected] if multi else rows[0]['label']}",10,"#b9dcd9")
        text(w-28,24,datetime.now().strftime("%Y-%m-%d  %H:%M"),9,"#d9e6ef",align="right")
        if pdf or fmt == "images":
            side=(w-82)/3
            for i, (label, raw) in enumerate(zip(["原图", rows[0]["label"]+" 水印副本", LABEL[selected]],pics)):
                x=28+i*(side+13)
                if raw:
                    with Image.open(BytesIO(raw)) as im:
                        ax=fig.add_axes([x/w,1-(88+side)/h,side/w,side/h])
                        ax.imshow(im.convert("RGB"))
                        ax.set_axis_off()
                else:
                    rect(x,88,side,side,"#f2f6fa")
                    text(x+side/2,88+side/2,"原图未缓存",10,MUTED,align="center")
                text(x+side/2,100+side,label,9,align="center")
        if pdf or fmt == "chart":
            y=302 if pdf else 93
            hits=sum(r["recovered"] for r in rows)
            text(28,y,"纠错前误码率  /  BER",12,INK,True)
            text(w-28,y,f"完整编号恢复   {hits} / {len(rows)}",11,TEAL,True,"right")
            y+=16
            rect(28,y,w-56,23,"#e7eff4")
            cols=[35, w*.285, w*.568,w*.68,w*.84]
            for x,s in zip(cols,["方法" if multi else "条件","BER（%）","误码 / 63","译出编号","结果"]):
                text(x,y+11,s,9,MUTED,True)
            y+=23
            step=26 if pdf else 29
            for i,r in enumerate(rows):
                color=TEAL if r["recovered"] else ORANGE
                if i%2==0:
                    rect(28,y,w-56,step,"#f4f8fa")
                mid=y+step/2
                text(cols[0],mid,r["label"] if multi else LABEL[r["condition"]],8.6)
                bar=w*.153
                rect(cols[1],mid-3,bar,6,"#dce7eb")
                rect(cols[1],mid-3,bar*r["ber"]/100,6,color)
                text(cols[2]-13,mid,f'{r["ber"]:.2f}',9,align="right")
                text(cols[2],mid,str(r["errors"])+" / 63",9)
                text(cols[3],mid,r["identifier"] or "未译出",9)
                text(cols[4],mid,"成功" if r["recovered"] else "未恢复",9,color,True)
                y+=step
            if pdf:
                if "psnr" in rows[0]:
                    y+=23
                    text(28,y,"画质与接口耗时",12,INK,True)
                    for i,r in enumerate(rows):
                        y+=24
                        p="∞" if r["psnr"] is None else f'{r["psnr"]:.2f}'
                        text(28,y,f'{r["label"]}({r["strength"]:g})  /  {r["device"].upper()}     PSNR {p} dB     SSIM {r["ssim"]:.4f}     '
                                  f'嵌入 {r["encode_ms"]:.2f} ms     提取 {r["decode_ms"]:.2f} ms',9)
                # 在短报告中补充当前示例的预测、目标和译码详情。
                if y < 545:
                    r = next(v for v in rows if v["condition"] == selected)
                    y += 24
                    text(28,y,f'逐位对照    /    {r["label"]}    ·    {LABEL[selected]}',11,INK,True)
                    text(w-28,y,'错误位标红，已纠正位标蓝',9,MUTED,align="right")
                    for col,(title,code) in enumerate([("目标码字",r["target"]),("纠错前预测",r["bits"]),
                                                      ("译码后码字",r["fixed"])]):
                        x0=28+col*182
                        text(x0,y+19,title,9,MUTED)
                        if code is None:
                            rect(x0,y+32,163,98,"#f2f6fa")
                            text(x0+81,y+81,"投票平局" if r["ties"] else "BCH 译码失败",9,ORANGE,False,"center")
                            continue
                        for i,bit in enumerate(code):
                            x=x0+i%9*18.3
                            top=y+32+i//9*14+(3 if i>=36 else 0)
                            color="#dff3ef" if i<36 else "#e8eef3"
                            if bit!=r["target"][i]:
                                color="#ffbbae"
                            elif col==2 and bit!=r["bits"][i]:
                                color="#acd7ff"
                            rect(x,top,16.6,12.5,color)
                            text(x+8.3,top+6.1,bit,8,INK,False,"center")
                    y+=143
                y+=22
                text(28,y,"读码说明",11,INK,True)
                text(28,y+20,"BER 由预测位和已知 63 位目标码字逐位比较得到。编号完全一致才计作成功。",9,MUTED)
                text(28,y+37,"BCH 最多保证纠正 5 位错误。单图结果仅供演示，不计入独立测试。",9,MUTED)
                rect(28,796,w-56,1,"#d4e2e6")
                text(28,812,"RS-WaterNet    /    海雾遥感图像数字水印与分发溯源",8,MUTED)
                text(w-28,812,"01  /  01",8,MUTED,align="right")
        buf=BytesIO()
        fig.savefig(buf,format="pdf" if pdf else "png",dpi=180 if pdf else 150)
        fig.clear()
    return (stem+".pdf" if pdf else stem+"-"+fmt+".png",
            "application/pdf" if pdf else "image/png",buf.getvalue())
