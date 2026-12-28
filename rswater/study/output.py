"""从保存的报告重建 CSV、图表和本地 HTML，不调用模型。"""
import csv
from html import escape

from ..artifacts import write_json
from ..data import fingerprint
from ..evaluate import load
from .figures import render
from .protocol import CONDITION, LABEL, ablation, bch_rows
from .pipeline import task_key

GROUPS={"fixed":"同强度 8","matched":"匹配 V1 画质","band40":"40 ± 0.5 dB",
        "reference":"仅作示例","test":"独立测试"}
TARGETS={"psnr":"PSNR","ssim":"SSIM","ber":"PNG 误码率","recovery":"PNG 恢复率",
         "jpeg70":"JPEG 70 恢复率","no_wrong":"无错误归属","no_false_matches":"无负例误匹配"}
PLOTS={"01-copies":"同一编号的局部放大","02-jpeg":"压缩质量与恢复率",
       "03-conditions":"各条件恢复率与误码率","04-tradeoff":"画质与恢复率曲线",
       "05-bch":"BCH 纠错前后","06-texture":"同强度下的残差",
       "07-band40":"40 dB 组","08-test":"独立测试","09-bch-test":"独立测试的纠错增益"}


def csv_file(dest,name,rows):
    if not rows:
        return
    with (dest/name).open("w",newline="",encoding="utf-8-sig") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def value(n,digits=2):
    return "—" if n is None else f"{float(n):.{digits}f}"


def results(bundle,test):
    for group,items in bundle["groups"].items():
        for r in items.values():
            yield group,r
    for r in test.values():
        yield "test",r


def differences(bundle,test):
    """同一个集合、同一个实验组内做差。正值表示该项数值高于 V1。"""
    for name,g in {**bundle["groups"],"test":test}.items():
        if "v1" not in g:
            continue
        ref=g["v1"]
        for m,r in g.items():
            if m=="v1":
                continue
            a,b=ref["quality"],r["quality"]
            gain=None if a["smooth"] in (None,0) or b["smooth"] is None else 100*(1-b["smooth"]/a["smooth"])
            for k,label in CONDITION.items():
                p,q=ref["conditions"][k],r["conditions"][k]
                yield {"集合":r["split"],"组别":GROUPS[name],"相对V1的方法":LABEL[m],
                       "条件":label,"V1强度":ref["strength"],"方法强度或步长":r["strength"],
                       "PSNR差_dB":b["psnr"]-a["psnr"],"SSIM差":b["ssim"]-a["ssim"],
                       "平滑区MAE降幅_%":gain,"恢复率差_百分点":100*(q["recovery"]-p["recovery"]),
                       "BER差_百分点":100*(q["ber"]-p["ber"]),"恢复份数差":q["recovered"]-p["recovered"]}


def tables(dest,bundle,test,device):
    overview,conditions,days,bch,latency,curve=[],[],[],[],[],[]
    seen=set()
    for group,r in results(bundle,test):
        m,s=r["method"],r["strength"]
        ident={"集合":r["split"],"组别":GROUPS[group],"算法":LABEL[m],"强度或步长":s}
        q,c=r["quality"],r["conditions"]
        png,jpg=c["png"],c["jpeg70"]
        fail="、".join(TARGETS.get(k,k) for k,v in r["targets"].items() if not v)
        overview.append({**ident,"PSNR_dB":q["psnr"],"SSIM":q["ssim"],
                 "平滑区MAE":q["smooth"],"平滑区图数":q["smooth_images"],
                 "纹理区MAE":q["textured"],"纹理区图数":q["textured_images"],
                 "PNG误码率_%":100*png["ber"],"PNG恢复率_%":100*png["recovery"],
                 "JPEG70恢复率_%":100*jpg["recovery"],"总查询":r["queries"],
                 "达标":r["passed"],"未达标项":fail})
        for k,label in CONDITION.items():
            z=c[k]
            conditions.append({**ident,"条件":label,"正例":z["n"],"恢复":z["recovered"],
                    "恢复率_%":z["recovery"]*100,"误码率_%":z["ber"]*100,"误码位数":z["bit_errors"],
                    "总位数":z["bits"],"错归属":z["wrong"],"拒识":z["rejected"],
                    "原图误匹配":z["original"]["false_matches"],"原图数":z["original"]["n"],
                    "未登记误匹配":z["unknown"]["false_matches"],"未登记数":z["unknown"]["n"],
                    "按日期等权恢复率_%":r["day_equal"][k]["recovery"]["mean"]*100})
            for day,a in sorted(r["days"].items()):
                stat=a["conditions"][k]
                days.append({**ident,"日期":day,"条件":label,"正例":stat["n"],
                             "恢复率_%":stat["recovery"]*100,"误码率_%":stat["ber"]*100,
                             "平均PSNR_dB":a["quality"]["psnr"],"平均SSIM":a["quality"]["ssim"]})
        key=(r["split"],m,s)
        if key in seen:
            continue
        seen.add(key)
        if m in ("v1","v2"):
            bch.extend(bch_rows(r))
        timing=bundle.get("timings",{}).get(task_key(m,s,"latency"))
        if timing and r["split"]=="val":
            a,b=timing["encode_median_p95"],timing["decode_median_p95"]
            latency.append({"算法":LABEL[m],"强度或步长":s,"执行设备":"cpu" if m=="dct" else device,
                           "预热":timing["warmup"],"次数":timing["n"],"嵌入中位_ms":a[0],
                           "嵌入P95_ms":a[1],"提取中位_ms":b[0],"提取P95_ms":b[1]})
    for m,scan in bundle.get("scans",{}).items():
        for p in scan["curve"]:
            curve.append({"集合":"val","算法":LABEL[m],"强度或步长":p["strength"],"PSNR_dB":p["psnr"],
                       "SSIM":p["ssim"],"PNG恢复率_%":p["png"]*100,"JPEG70恢复率_%":p["jpeg70"]*100,
                       "40dB选中":p==scan["selected40"],"匹配组":p==scan["matched"]})
    files={"overview.csv":overview,"conditions.csv":conditions,"by_day.csv":days,"bch.csv":bch,
           "latency.csv":latency,"sweep.csv":curve,"differences.csv":list(differences(bundle,test))}
    for filename,rows in files.items():
        csv_file(dest,filename,rows)
    return files


def table(headers,rows):
    header="".join(f"<th>{escape(str(v))}</th>" for v in headers)
    cells="".join("<tr>"+"".join(f"<td>{escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{cells}</tbody></table></div>'


def overview_html(items):
    rows=[]
    for r in items.values():
        q=r["quality"]
        p,j=r["conditions"]["png"],r["conditions"]["jpeg70"]
        score="、".join(TARGETS.get(k,k) for k,v in r["targets"].items() if not v)
        rows.append((LABEL[r["method"]],f"{r['strength']:g}",value(q["psnr"]),value(q["ssim"],4),
                  f"{p['ber']:.3%}",f"{p['recovery']:.2%}",f"{j['recovery']:.2%}",
                  value(q["smooth"],3),value(q["textured"],3),score or "全部达标"))
    return table(("方法","强度 / Δ","PSNR · dB","SSIM","PNG 误码","PNG 恢复","JPEG 70 恢复","平滑区 MAE","纹理区 MAE","未达标项"),rows)


def texture_text(bundle):
    texture=bundle["texture"]
    s=texture["same_strength"]
    text=(f"同为强度 8 时，V2 相对 V1 的 PSNR 变化 {s['psnr_delta']:+.2f} dB，"
          f"JPEG 70 恢复率变化 {s['jpeg70_delta_pp']:+.2f} 个百分点。")
    t=texture["matched"]
    if "matched" not in bundle["groups"]:
        return text+" 完整的匹配组验证尚未完成。"
    if not t or not t["evidence_sufficient"]:
        return text+" 匹配组的画质或平滑区样本不满足比较条件，暂不判断是否采用 V2。"
    gain=100*t["smooth_mae_reduction"]
    change=f"下降 {gain:.2f}%" if gain>=0 else f"上升 {-gain:.2f}%"
    verdict="满足预设条件，推荐 V2。" if t["selection"]=="v2" else "未满足 V2 的全部采用条件，保留 V1。"
    return (text+f" 匹配画质后，两者相差 {t['psnr_gap']:.3f} dB，平滑区 MAE {change}，"
            f"JPEG 70 恢复率变化 {-100*t['jpeg70_drop']:+.2f} 个百分点。"+verdict)


STYLE="""body{margin:0;background:#f3f6f9;color:#18314b;font:16px/1.7 'Microsoft YaHei',sans-serif}
main{max-width:1130px;margin:auto;padding:28px 4% 80px}
header{padding:24px 32px;background:#112f49;color:white;border-bottom:5px solid #17ac9a}
h1{font-size:30px;margin:4px 0}header small{letter-spacing:2px;color:#9adfdb}
h2{margin:34px 0 12px}h3{font-size:17px;margin:20px 0 5px}
a{color:#1064a7}nav{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}
.scroll{overflow:auto}table{width:100%;font-size:14px;white-space:nowrap;border-collapse:collapse;background:white}
td,th{text-align:right;padding:10px;border-bottom:1px solid #dce5ed;font-variant-numeric:tabular-nums}
th{background:#e2edf5}td:first-child,th:first-child{text-align:left;font-weight:600}
p{max-width:85ch}figure{margin:18px 0}img{width:100%;display:block}small{color:#52677d}
@media print{body{background:white}nav{display:none}figure,table{break-inside:avoid}h2,h3{break-after:avoid}}"""


def html(dest,bundle,test,files,meta):
    groups=bundle["groups"]
    title="水印对比与消融" if bundle.get("example") else "阶段结果 · 水印对比与消融"
    items=[f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>{title}</title><style>{STYLE}</style><body><main>',
           f'<header><small>RS-WATERNET　 /　 EXPERIMENTS</small><h1>{title}</h1>验证集 {meta["counts"]["val"]} 张原图 · 每图 3 个已登记编号 · 14 种条件 · 权重 {meta["weights"][:12]}</header>']
    links={"overview.csv":"汇总表","conditions.csv":"全部条件","differences.csv":"相对 V1 的变化","by_day.csv":"逐日数据",
           "bch.csv":"BCH 纠错","latency.csv":"时延","sweep.csv":"强度曲线"}
    items.append("<nav>"+"".join(f'<a href="{name}">{title}</a>' for name,title in links.items() if files[name])+"</nav>")
    def insert(key):
        if (dest/(key+".png")).is_file():
            items.append(f'<figure><a href="{key}.png"><img loading="lazy" alt="{PLOTS[key]}" src="{key}.png"></a></figure>')
    if "matched" in groups:
        target=bundle["selection"]["target"]
        items.extend(["<h2>验证集 · 相近画质下的比较</h2>",
                      f"<p>以强度 8 的 V1 为基准，逐一寻找 PSNR 距 {target:.2f} dB 不超过 0.2 dB 的实测点。每个方法与 V1 比较，缺失项不参与排名。</p>",
                      overview_html(groups["matched"])])
        missing=[LABEL[m] for m in LABEL if m not in groups["matched"]]
        if missing:
            items.append("<p>未匹配画质的算法为 "+"、".join(missing)+"。</p>")
        items.append("<small>未达标项按全部验收条件列出。恢复率和 BER 之差按百分点计算，详细数值见「相对 V1 的变化」。</small>")
        if "reference" in groups:
            items.extend(["<h3>仅作示例 · DCT 未命中两个画质目标</h3>",overview_html(groups["reference"])])
        ex=bundle["example"]
        items.append(f'<small>下图来自验证集首张图 {escape(ex["file"])}，编号 {escape(ex["uid"])}。该图不代表全体样本。</small>')
        for k in ("01-copies","02-jpeg","03-conditions"):
            insert(k)
    items.extend(["<h2>纹理加权 · 同强度消融</h2>",overview_html(groups["fixed"]),
                  f'<p>{texture_text(bundle)}</p>',
                  "<small>V1 与 V2 共用权重。MAE 为每通道平均绝对灰度改动，按原图局部亮度波动划分区域。平滑区不等同于海雾区。</small>"])
    insert("06-texture")
    items.extend(["<h2>BCH · 解码环节消融</h2>",
                  "<p>两列使用相同的神经网络输出。比较直接取前 36 位和对 63 位结果纠错后的完整编号恢复率。这里没有重新训练无 BCH 模型。</p>"])
    insert("05-bch")
    items.append(table(("V1 强度 8 · 验证集","直接读取","BCH 纠错后","变化"),
                 [(CONDITION[t["condition"]],f'{t["direct"]}/{t["n"]}',f'{t["bch"]}/{t["n"]}',
                   f'{t["delta_pp"]:+.2f} 个百分点') for t in bch_rows(groups["fixed"]["v1"])
                  if t["condition"] in ("png","jpeg70","jpeg30","scale0.75_jpeg70")]))
    if bundle.get("scans"):
        items.append("<h2>强度扫描 · 40 ± 0.5 dB</h2>")
        items.append("<p>只在目标区间内选 JPEG 70 恢复率最高的点，同分取较小强度。曲线中的点来自验证集，不外推。</p>")
        if "band40" in groups:
            absent=[LABEL[m] for m in LABEL if m not in groups["band40"]]
            if absent:
                items.append("<p>未进入区间的算法为 "+"、".join(absent)+"。这些方法仅展示曲线。</p>")
            if groups["band40"]:
                items.append(overview_html(groups["band40"]))
            if len(groups["band40"])<2:
                items.append("<p>该画质区间不足两种方法，不做横向排名。</p>")
        insert("04-tradeoff")
        insert("07-band40")
    if files["latency.csv"]:
        items.extend(["<h2>嵌入与提取时延</h2><p>单位为毫秒。固定验证图，预热 10 次后测 50 次，不含读写文件。跨设备时间仅表示本机耗时。</p>",
                      table(list(files["latency.csv"][0]),[[value(v,3) if isinstance(v,float) else v for v in t.values()] for t in files["latency.csv"]])])
    if test:
        items.extend(["<h2>独立测试 · 已锁定的配置</h2>",
                      "<p>按验证集选定的参数评估。V1 如与历史正式结果一致则复用。已查看过 V1 的测试成绩，本次对比属于补充分析。</p>",
                      overview_html(test)])
        insert("08-test")
        insert("09-bch-test")
    items.append("<h2>如何读表</h2><p>恢复率按完整编号统计，误码率按纠错前的 63 位统计。各方法共用编号和失真种子。数据表以副本为单位，另列按观测日等权的统计。未观察到误匹配不能证明实际风险为零。</p></main></body></html>")
    (dest/"index.html").write_text("\n".join(items),encoding="utf-8")


def export(folder):
    meta=load(folder/"manifest.json")
    if (folder/"validation.json").is_file():
        bundle=load(folder/"validation.json")
        if (folder/"frozen.json").is_file():
            lock=load(folder/"frozen.json")
            if lock["validation"]!=fingerprint(folder/"validation.json") or lock["manifest"]!=fingerprint(folder/"manifest.json"):
                raise ValueError("锁定后的验证数据或配置已改变，已停止重绘")
        if bundle["example_sha256"]!=fingerprint(folder/"example.npz"):
            raise ValueError("验证集样例文件已改变，已停止重绘")
    elif (folder/"fixed.json").is_file():
        fixed=load(folder/"fixed.json")
        bundle=dict(groups={"fixed":fixed},texture=ablation({"fixed":fixed,"matched":{}}))
        if (folder/"choices.json").is_file():
            bundle["scans"]={m:load(folder/f"scan-{m}.json") for m in LABEL}
    else:
        raise ValueError("同强度阶段还没有完成，请加 --resume 继续运行")
    test=load(folder/"test.json") if (folder/"test.json").exists() else {}
    dest=folder/"report"
    dest.mkdir(exist_ok=True)
    files=tables(dest,bundle,test,meta["device"])
    write_json(dest/"summary.json",dict(overview=files["overview.csv"],texture=bundle["texture"],
               choices=bundle.get("selection"),weights=meta["weights"],index=meta["index"]))
    render(folder,dest,bundle,test)
    html(dest,bundle,test,files,meta)
    print(f"\n报告已生成  {dest/'index.html'}",flush=True)
