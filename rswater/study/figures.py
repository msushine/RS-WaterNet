"""离线生成论文插图。统一坐标、残差倍率和取样位置，不依赖桌面窗口。"""
from math import isfinite

import numpy as np

from .protocol import LABEL, CONDITION, bch_rows

INK="#18314b"
MUTED="#51667d"
GRID="#dce5ed"
COLORS={"v1":"#1266ac","v2":"#00826c","dct":"#b35513"}
MARKERS={"v1":"o","v2":"s","dct":"^"}


def setup():
    try:
        import matplotlib as mpl
        mpl.use("Agg")
        from matplotlib import font_manager as fm
    except ImportError as exc:
        raise ValueError("绘图需要 matplotlib，请安装到运行本项目的 Python 环境中") from exc
    fonts={f.name for f in fm.fontManager.ttflist}
    found=[s for s in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","Source Han Sans SC","SimSun") if s in fonts]
    if not found:
        raise ValueError("缺少中文字体，请安装微软雅黑或 Noto Sans CJK SC 后重新出图")
    mpl.rcParams.update({"font.family":[found[0],"DejaVu Sans"],"axes.unicode_minus":False,
               "font.size":11,"axes.spines.top":False,"axes.spines.right":False,
               "axes.labelcolor":INK,"text.color":INK,"axes.edgecolor":GRID,
               "xtick.color":MUTED,"ytick.color":MUTED,"axes.titleweight":"bold",
               "legend.frameon":False,"axes.axisbelow":True,"grid.color":GRID,
               "figure.facecolor":"white","savefig.facecolor":"white"})


def grid(title,subtitle,size=(11.6,6.4),rows=1,cols=1,**kw):
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(rows,cols,figsize=size,squeeze=False,**kw)
    fig.text(.046,.953,title,va="top",fontsize=18,weight="bold")
    fig.text(.046,.885,subtitle,va="top",fontsize=10.5,color=MUTED)
    fig.subplots_adjust(left=.095,right=.96,bottom=.126,top=.78)
    return fig,axes


def save(fig,path):
    import matplotlib.pyplot as plt
    try:
        fig.savefig(path,dpi=185,bbox_inches="tight",pad_inches=.24)
    finally:
        plt.close(fig)


def line(ax,m,x,y):
    ax.plot(x,y,label=LABEL[m],color=COLORS[m],marker=MARKERS[m],
            markersize=6,linewidth=2,linestyle={"v1":"-","v2":"--","dct":"-."}[m])


def jpeg(group,path,scope):
    fig,axes=grid("JPEG 压缩后的完整编号恢复率",scope+"   /   质量因子越小，压缩越强。曲线使用相同的编号和原图。")
    ax=axes[0,0]
    levels=[30,50,70,85,95]
    ys=[]
    for m,r in group.items():
        y=[100*r["conditions"][f"jpeg{q}"]["recovery"] for q in levels]
        line(ax,m,levels,y)
        ys.extend(y)
    ax.set_xticks(levels)
    ax.set(xlabel="JPEG 质量因子",ylabel="恢复率（%）",ylim=(max(0,min(ys)-max(1,(100-min(ys))*.12)),100.35))
    ax.grid(axis="y")
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1.0))
    save(fig,path)


def matrix(group,path,scope):
    from matplotlib.colors import LinearSegmentedColormap
    cmap=LinearSegmentedColormap.from_list("water",["#f0f6fb","#a1d3df","#2385a2","#124869"])
    fig,axes=grid("14 种条件下的水印提取表现",scope+"   /   左侧为完整编号恢复率，右侧为纠错前的比特误码率。数值均为百分比。",size=(11.6,8.5),cols=2)
    fig.subplots_adjust(left=.226,top=.755,wspace=.16)
    for i,(key,label) in enumerate((("recovery","编号恢复率 ↑"),("ber","比特误码率 ↓"))):
        ax=axes[0,i]
        vals=np.array([[100*r["conditions"][c][key] for r in group.values()] for c in CONDITION])
        lo,hi=vals.min(),vals.max()
        if hi-lo<1:
            lo,hi=(max(0,hi-1),hi) if hi>=1 else (0,1)
        ax.imshow(vals,cmap=cmap,aspect="auto",vmin=lo,vmax=hi)
        for (j,k),v in np.ndenumerate(vals):
            ax.text(k,j,f"{v:.2f}",ha="center",va="center",
                    color="white" if (v-lo)/(hi-lo)>.62 else INK,fontsize=10.5)
        ax.set_xticks(range(len(group)),[LABEL[m] for m in group])
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(CONDITION)),list(CONDITION.values()) if i==0 else [])
        ax.set_title(label,pad=15)
        ax.tick_params(length=0,pad=7)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.046,.056,"两张表分别按各自的数值范围着色。色深表示数值较大，跨表比较请看数字。",color=MUTED,fontsize=10)
    save(fig,path)


def tradeoff(scans,target,path):
    fig,axes=grid("图像质量与 JPEG 70 恢复率",f"验证集   /   浅橙色为 40 ± 0.5 dB，浅蓝色为 V1 强度 8 的参考画质 {target:.2f} ± 0.2 dB。")
    ax=axes[0,0]
    ax.axvspan(39.5,40.5,color="#fcede0")
    ax.axvspan(target-.2,target+.2,color="#dfecfa")
    for method,s in scans.items():
        pts=sorted((float(p["psnr"]),100*p["jpeg70"]) for p in s["curve"] if isfinite(float(p["psnr"])))
        if pts:
            line(ax,method,*zip(*pts))
    ax.set(xlabel="平均 PSNR（dB）",ylabel="编号恢复率（%）",ylim=(-2,103))
    ax.grid(axis="y")
    ax.legend(ncol=3,loc="lower center",bbox_to_anchor=(.5,1))
    save(fig,path)


def bch(r,path,scope):
    b=list(bch_rows(r))
    fig,axes=grid("同一份预测结果的 BCH 纠错增益",scope+"   /   直接读前 36 位，与使用全部 63 位做 BCH 纠错后读取编号进行比较。",size=(11.6,8))
    fig.subplots_adjust(left=.216,right=.83,top=.8,bottom=.11)
    ax=axes[0,0]
    for i,p in enumerate(b):
        x,y=p["direct_pct"],p["bch_pct"]
        ax.plot([x,y],[i,i],color="#9ab5ca",lw=2.5)
        ax.scatter(x,i,color=COLORS["dct"],marker="s",s=46,label="直接读取" if not i else None,zorder=4)
        ax.scatter(y,i,color=COLORS["v1"],s=51,label="BCH 纠错" if not i else None,zorder=4)
        ax.text(1.03,i,f"{p['delta_pp']:+.2f} 个百分点",transform=ax.get_yaxis_transform(),va="center",fontsize=10)
    ax.set_yticks(range(len(b)),list(CONDITION.values()))
    ax.invert_yaxis()
    ax.set_xlim(max(-2,min(min(p["direct_pct"],p["bch_pct"]) for p in b)-5),102)
    ax.set_xlabel("完整编号恢复率（%）")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1),ncol=2)
    ax.grid(axis="x")
    save(fig,path)


def smooth_crop(src):
    """按原图亮度标准差选最平滑的网格块，不使用算法输出选区域。"""
    h,w=src.shape[:2]
    n=min(h,w,128)
    luma=src.astype("float32") @ np.array([.299,.587,.114],dtype="float32")
    cells=luma[:h//n*n,:w//n*n].reshape(h//n,n,w//n,n)
    std=cells.std((1,3))
    y,x=np.unravel_index(std.argmin(),std.shape)
    return int(x*n),int(y*n),n


def samples(folder,dest,meta):
    from matplotlib.patches import Rectangle
    with np.load(folder/"example.npz",allow_pickle=False) as file:
        pics={k:file[k] for k in ("original","dct","v1","v2")}
    src=pics["original"]
    s=meta["strengths"]
    scope="匹配组" if meta["matched"] else "示意组，DCT 未匹配画质"
    fig,axes=grid("相同原图与编号下的水印副本",f"验证集首张图   /   {scope}。上排为完整图像，下排为中央 256 × 256 像素区域。",(12,8.6),2,3)
    fig.subplots_adjust(left=.045,right=.955,top=.805,bottom=.03,wspace=.05,hspace=.04)
    h,w=src.shape[:2]
    a=min(h,w,256)//2
    y,x=h//2,w//2
    for i,(m,title) in enumerate((("original","原始图像"),("dct",f"DCT-QIM   Δ = {s['dct']:g}"),("v1","V1   强度 8"))):
        img=pics[m]
        axes[0,i].imshow(img)
        axes[0,i].add_patch(Rectangle((x-a,y-a),2*a,2*a,fill=False,ec="#ffcf67",lw=1.6))
        axes[0,i].set_title(title,pad=9)
        axes[1,i].imshow(img[y-a:y+a,x-a:x+a],interpolation="nearest")
    for ax in axes.flat:
        ax.axis("off")
    save(fig,dest/"01-copies.png")
    x,y,n=smooth_crop(src)
    fig,axes=grid("纹理加权对局部像素改动的影响",f"同强度 8   /   白框选自原图中亮度波动最小的 {n} × {n} 网格块。下排放大该区域，残差统一显示为绝对差 × 20。",(12,8.6),2,3)
    fig.subplots_adjust(left=.045,right=.955,top=.805,bottom=.03,wspace=.05,hspace=.04)
    for i,(m,title) in enumerate((("original","原始图像"),("v1","V1   绝对残差"),("v2","V2   绝对残差"))):
        img=src if not i else (20*np.abs(pics[m].astype(np.int16)-src)).clip(0,255).astype("uint8")
        axes[0,i].imshow(img)
        axes[0,i].add_patch(Rectangle((x,y),n,n,fill=False,ec="white",lw=1.4))
        axes[0,i].set_title(title,pad=9)
        axes[1,i].imshow(img[y:y+n,x:x+n],interpolation="nearest")
    for ax in axes.flat:
        ax.axis("off")
    save(fig,dest/"06-texture.png")


def render(folder,dest,bundle,test):
    fixed=bundle["groups"]["fixed"]
    bch(fixed["v1"],dest/"05-bch.png","V1 强度 8 · 验证集")
    if bundle.get("scans"):
        tradeoff(bundle["scans"],fixed["v1"]["quality"]["psnr"],dest/"04-tradeoff.png")
    if bundle.get("example"):
        samples(folder,dest,bundle["example"])
        matched=bundle["groups"]["matched"]
        group=matched if len(matched)>1 else fixed
        scope="验证集 · 对齐 V1 画质" if group is matched else "验证集 · 仅同强度 V1/V2，画质未匹配"
        jpeg(group,dest/"02-jpeg.png",scope)
        matrix(group,dest/"03-conditions.png",scope)
        if len(bundle["groups"].get("band40",{}))>1:
            matrix(bundle["groups"]["band40"],dest/"07-band40.png","验证集 · 40 ± 0.5 dB")
    if test:
        matrix(test,dest/"08-test.png","独立测试 · 参数由验证集决定")
        bch(test["v1"],dest/"09-bch-test.png","V1 强度 8 · 独立测试")
