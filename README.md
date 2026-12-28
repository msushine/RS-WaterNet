# RS-WaterNet

海雾遥感图像数字水印与分发溯源。为 1024 × 1024 的 RGB 图像写入 36 位分发编号，通过 BCH 编码得到 63 位码字。提取时无需原图，解码后在本机登记库中核对编号、算法和文件摘要。

本地 Web 界面包含系统概览、水印嵌入、提取与溯源、鲁棒性测试、实验分析、分发记录六个页面。可对比 V1、共享权重的纹理加权 V2 和 DCT-QIM，观察 JPEG、噪声、缩放等 14 种传播条件下的误码与恢复情况。

## 快速开始

在项目根目录操作。已配置好 PyTorch 的 Windows 用户可以直接运行 `.\ui.cmd`。新环境推荐 Python 3.11。

```sh
python -m venv .venv
```

Windows PowerShell 运行 `.\.venv\Scripts\Activate.ps1`，Linux 或 macOS 运行 `source .venv/bin/activate`。也可以在项目根目录执行 `conda env create -f environment.yml` 和 `conda activate rs-waternet`，跳过下面的安装命令。

```sh
python -m pip install -r requirements.txt
python -m ui.app
```

打开 [本机界面](http://127.0.0.1:8765/)。可加 `--cpu` 强制使用 CPU、`--no-browser` 关闭自动打开、`--port 8766` 换端口。按 Ctrl+C 停止服务。指定 CUDA 或 CPU 版 PyTorch 时，可在安装其余依赖前先安装与设备匹配的构建版本。

| 当前资源 | 可用功能 |
| --- | --- |
| 只有源码和依赖 | 合成测试图或本地上传，DCT-QIM 嵌入、盲核验、失真测试、登记与历史实验浏览 |
| 另有校验通过的权重 | 增加 V1、V2、六个完整案例及三算法实时对比 |
| 另有授权观测数据和索引 | 可选用训练子集图像。验证集和独立测试集不作为演示样例 |

**第一次体验**　进入“水印嵌入”，选择内置样例，填写虚拟接收方并生成 PNG 副本。在“提取与溯源”中上传该副本，检查编号与文件摘要。进入“鲁棒性测试”，选择 JPEG 70 模拟传播，比较原副本和压缩图。JPEG 70 是编码质量参数，不代表文件保留 70% 大小。

## 启用 V1 和 V2

安装权重不需要重新训练。已有研究目录会优先复用原始 `runs/v1_run01/best-C.pt`。拿到单独的权重文件后，在项目根目录执行下列命令，把第二行的文件名换为实际路径。

```sh
python -m scripts.model status
python -m scripts.model import rswaternet-v1.pt
python -m ui.app
```

导入工具按照 [权重清单](pretrained/manifest.json) 核对字节数和 SHA-256，再保存到 `pretrained/`。含权重的离线资源包可跳过导入，仍需要 Python 依赖。应用启动不会联网下载模型。请只使用来源可信的权重。

## 已归档的结果

以下摘自 [compare01 汇总表](results/report/overview.csv)。独立测试包含 101 张图、每张 3 个编号。V1 的 PNG 和 JPEG 70 均恢复 301 / 303 份。

| 算法 | 强度或步长 | PSNR (dB) | SSIM | PNG 恢复率 | JPEG 70 恢复率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 | 8 | 45.77 | 0.9964 | 99.34% | 99.34% |
| V2 | 10 | 45.30 | 0.9974 | 100.00% | 100.00% |
| DCT-QIM | 19 | 45.27 | 0.9864 | 100.00% | 100.00% |

V1 验证集 PNG 误码率为 1.074%，超过预设的 1% 门槛。独立测试的横向比较在查看 V1 成绩后进行，仅作补充分析。完整的分条件结果见 [conditions.csv](results/report/conditions.csv)，BCH 消融见 [bch.csv](results/report/bch.csv)。合成图只用于演示和工程自检。

![独立测试各传播条件下的恢复表现](results/report/08-test.png)

## 开发与复核

```sh
python -m unittest discover -s tests -p test_portable.py -v
python -m ui.checks
```

以上命令使用临时登记库，仅做工程检查和推理。原研究测试另有数据和运行条件。运行研究命令前，先阅读对应说明。

- [可视化系统使用说明](docs/可视化系统使用说明.md) 涵盖案例、指标、导出与排查。
- [工程与发布](docs/工程与发布.md) 介绍环境、可选数据、校验流程和打包。
- [训练说明](docs/训练说明.md) 记录原有训练阶段、门槛与文件含义。

服务仅监听本机。登记库、原始图片和带水印副本请留在本地。核验结果只提供分发线索，不能单独认定泄露责任。源码、权重与数据的许可范围请分别确认。
