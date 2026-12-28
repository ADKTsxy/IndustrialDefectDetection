# IndustrialDefectDetection

复现 M3DM，并测试 RGB 保持完整、测试集 XYZ 随机缺失时的异常检测性能。
目标数据集为 MVTec 3D-AD 和 Eyecandies。

**运行入口**　见 [GPU_RUNBOOK.md](GPU_RUNBOOK.md)。目前在 bagel 和 CandyCane 上做过真实权重的 CPU 小规模联调，正式 CUDA 基线和随机丢点成绩待测。

## 首次使用

在安装了 Git 和 Python 的环境中运行以下命令。恢复源码只需 Python 标准库。

```bash
git clone --recurse-submodules https://github.com/ADKTsxy/IndustrialDefectDetection.git
cd IndustrialDefectDetection
python scripts/m3dm.py prepare
```

若主仓库已经克隆，在仓库根目录先执行 `git submodule update --init --recursive`，再执行上面的 prepare 命令。

| 路径 | 内容 |
|---|---|
| `third_party/M3DM/` | [官方 M3DM](https://github.com/nomewang/M3DM) 子模块，固定到 `62b7f46`，保留上游 MIT 许可 |
| `patches/m3dm.patch` | 项目对预处理、数据加载、测试丢点、参数和说明文件的修改，包含数据配对与低内存 DBSCAN 代码 |
| `M3DM/` | 由官方版本和补丁生成的运行目录。模型与预处理命令见其中的 README.md |
| `benchmark/` | 本项目的 CPU 检查脚本、输入统计 CSV 和早期池化预实验 |
| `samples/` | 本地样本，需单独准备。数据集、权重和运行输出均不提交 |

## 官方数据

原始压缩包可放在 `datasets/downloads/`，该目录已由 Git 忽略。解压后按下面的路径检查目录层级。

| 来源 | 原始目录示例 | 用途 |
|---|---|---|
| [MVTec 3D-AD](https://www.mvtec.com/research-teaching/datasets/mvtec-3d-ad) | `datasets/mvtec3d/bagel/train/good/xyz/` | [原论文](https://openaccess.thecvf.com/content/CVPR2023/papers/Wang_Multimodal_Industrial_Anomaly_Detection_via_Hybrid_Fusion_CVPR_2023_paper.pdf)复现 |
| [Eyecandies](https://eyecan-ai.github.io/eyecandies/download) | `datasets/eyecandies/CandyCane/test_public/data/` | 扩展评测。使用公开测试集的合并标注，排除无标注的 test_private |

从主仓库根目录运行单类别预处理。输出目录应为新路径。

```bash
python M3DM/utils/preprocessing.py datasets/mvtec3d --category bagel --output-dir datasets/mvtec3d_bagel --low-memory --seed 42
python M3DM/utils/preprocess_eyecandies.py --dataset_path datasets/eyecandies --category CandyCane --target_dir datasets/eyecandies_candycane
python benchmark/check_alignment.py datasets/mvtec3d_bagel --category bagel
python benchmark/check_alignment.py datasets/eyecandies_candycane --category CandyCane
```

上述 bagel 命令使用 Open3D 拟合平面，并用 SciPy 分块计算 DBSCAN。每个网格单元内的点互为邻居，先合并单元内核心点，再对无法直接判断连通性的单元对计算距离。所有原始有效点均参与计算，参数仍为 eps 0.006、min_points 30。省略 `--low-memory` 可使用默认 Open3D 聚类。完整分辨率的两种输出尚未逐张对照，正式复现需记录后端及随机种子。

## 核对整类原始文件和模型输入

以下命令检查已处理的文件与原始数据是否配对，核对 bagel 保留点的坐标、颜色和 GT，检查 CandyCane 的重投影误差。随后用真实测试加载器检查每张图的 RGB、GT、标签、路径、丢点数和深度同步。输出 CSV 需要新文件名。

```bash
python -B benchmark/verify_category.py mvtec3d datasets/mvtec3d datasets/mvtec3d_bagel bagel results/checks/bagel.csv
python -B benchmark/verify_category.py eyecandies datasets/eyecandies datasets/eyecandies_candycane CandyCane results/checks/candycane.csv
python -B benchmark/plot_inputs.py
```

默认测试比例为 0%、10%、30%、50%、70%、90%，种子为 42。每行对应一张测试图和一种比例。`valid` 与 `retained` 分别为丢点前后的有效点数，`gt_retained` 统计标注区域中保留的有效点。Matplotlib 示例图保存在 `results/checks/input_examples.png`。CSV 和图仅说明输入情况。

## CPU 验证

在装有 NumPy、Pillow、tifffile、SciPy、PyTorch 和 torchvision 的环境中运行。
本地样本放在 `samples/eyecandies_preprocessed/CandyCane/test/`，使用 good 的 03、04 和 bad 的 32、33。

```bash
python scripts/m3dm.py check
python -B benchmark/test_preprocessing.py
python -B benchmark/check_alignment.py
python -B benchmark/test_loader.py
python -B benchmark/check_dropout.py samples/eyecandies_preprocessed --category CandyCane
```

`test_preprocessing.py` 还需 PyYAML 和 Open3D。它在临时目录生成带已知坐标和标注的合成样本，无需下载数据。
`check_alignment.py` 默认读取本地 CandyCane 数据，也可传入预处理目录和 `--category bagel` 等参数。
示例输出见 [candycane_alignment.csv](benchmark/candycane_alignment.csv)。`partial_zero` 统计仅部分坐标为零的位置。
`gt224` 统计加载器实际返回的缺陷像素，`gt_on_xyz_grid` 统计将同一标注按 XYZ 采样规则缩放后的缺陷像素。
`xor_pixels` 统计两张掩码取值不同的位置数，只作诊断，未修改 GT。非测试行的缩放统计留空。

加载器测试覆盖 4 张图、7 个丢点比例、3 个种子。100% 丢点只测输入边界。
`benchmark/candycane_input_check.csv` 记录点数和邻域半径，不代表模型成绩。
原版点云算子需要 CUDA 扩展。正式单类评测需要该类完整训练和测试数据及三份权重，十类均值需要对应数据集的全部类别。

## 修改与同步

直接在 `benchmark/` 编辑实验脚本。涉及 M3DM 的修改在生成的 `M3DM/` 下进行，
保留 `third_party/M3DM/` 的官方版本。修改后运行以下命令，将本地差异写回主仓库。

```bash
python scripts/m3dm.py save
python scripts/m3dm.py check
git diff -- patches/m3dm.patch
```

提交时一并提交补丁。save 只收集上游已跟踪的文件和 `scripts/m3dm.py` 的 `EXTRA` 列表。
如在运行目录新增源码，先把相对路径加入该列表。其他新文件不会被自动收集。
切换版本前先检查并保存改动。若已有运行目录和补丁不一致，prepare 会停止以防覆盖。
确认本地修改已保存后，将旧运行目录改名备份到仓库外，再执行 prepare 即可重新生成。
