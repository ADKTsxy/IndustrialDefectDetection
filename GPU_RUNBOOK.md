# M3DM 单类复现与随机丢点评测

先在 bagel、CandyCane 分别验证原始 CUDA 算子，再运行对应类别的完整测试集。只在测试阶段删除 XYZ 有效点，保留 RGB、GT 和网格，深度同步清零。各类别单独建库，两个数据集分开汇总。以下命令在仓库根目录执行，每次输出使用新目录。

## 1. 准备输入

按 [README.md](README.md) 恢复代码，或使用本地离线包中的恢复说明。运行 `python scripts/m3dm.py check` 确认工作副本与固定子模块和补丁一致。单类默认读取 `datasets/mvtec3d_bagel/bagel` 与 `datasets/eyecandies_candycane/CandyCane`。后者仅评测 test_public。bagel 本地预处理使用低内存 DBSCAN，RANSAC 种子 42，尚未逐图验证与默认 Open3D 完全等价。

三份[上游权重](https://github.com/nomewang/M3DM)放在 `checkpoints/`。离线包已包含权重，以下是按实际文件名列出的获取入口。

| 分支 | 文件 |
|---|---|
| RGB | [dino_vitbase8_pretrain.pth](https://drive.google.com/file/d/17s6lwfxwG_nf1td6LXunL-LjRaX67iyK/view?usp=sharing) |
| XYZ | [pointmae_pretrain.pth](https://drive.google.com/file/d/1-wlRIz0GM8o6BuPTJz4kTt6c_z1Gh6LX/view?usp=sharing) |
| 融合 | [uff_pretrain.pth](https://drive.google.com/file/d/1Z2AkfPqenJEv-IdWhVdRcvVQAsJC4DxW/view?usp=sharing) |

## 2. 环境与资源

建议先申请一张 NVIDIA GPU，显存 24 GB、主机内存 64 GB，使用 Linux。此为预留建议，尚无显存或峰值内存实测。每张训练图在三路 float32 特征库占用约 39 MiB。抽样前 bagel 仅特征约 9.30 GiB，CandyCane 约 15.29 GiB，拼接、投影和距离矩阵还需额外主机内存。一次跑一类。

优先使用课题组已有的兼容环境。上游使用 PyTorch 1.9 和 CUDA 11.3，本项目离线加载使用 `torch.load(weights_only=True)`，需要支持此参数和安全加载 Namespace 的新版本。CPU 联调使用 Python 3.10、torch 2.14.1+cpu 和 torchvision 0.29.2+cpu。RTX 4080 上的 torch 2.14.1+cu126 和 torchvision 0.29.1+cu126 已通过基础矩阵运算和 CPU 合成测试，专用算子待验证。无需重新训练 UFF。

```bash
nvidia-smi
nvcc --version
python -c "import torch, torchvision; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
python -m pip install -r requirements-eval.txt ninja
python -m pip check
```

### PointNet2 构建与加载检查

在 Linux 的 m3dm 环境中使用 [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch/tree/b5ceb6d9ca0467ea34beb81023f96ee82228f626)。已有下列提交时直接运行最后一行。CUDA_HOME 默认取 `~/miniconda3/envs/m3dm-cuda126`，也可指定同版本工具链。

```bash
mkdir -p "$HOME/m3dm_setup"
git clone https://github.com/erikwijmans/Pointnet2_PyTorch.git "$HOME/m3dm_setup/Pointnet2_PyTorch"
git -C "$HOME/m3dm_setup/Pointnet2_PyTorch" checkout --detach b5ceb6d9ca0467ea34beb81023f96ee82228f626
python -B scripts/build_pointnet2.py
```

脚本校验提交，导出临时副本，仅调整 setup.py 和 pointnet2_utils.py 中的架构设置。隐藏 GPU，指定 8.9，限制 Ninja 为单任务。使用当前环境离线构建 wheel，禁止导入时回退到即时编译。成功后打印本次独立生成的 wheel 完整路径。该检查不会安装包或执行 GPU 内核。

确认构建和加载通过后，用 `python -m pip install --no-index --no-deps` 加上本次打印的完整 wheel 路径安装到当前环境。不要用通配符混选旧版本。在空闲且允许使用的单卡上另行验证 FPS 和 gather 数值。KNN_CUDA 需单独检查兼容性。

在仓库根目录用 `python -B scripts/check_pointnet2.py --gpu 1` 检查物理卡 1。脚本按 UUID 限定单卡，检测到已有计算进程或利用率非零时跳过，不自动换卡。检查不能预留 GPU。脚本调用 M3DM 的 fps，用 8 个合成点逐项核对 6 个采样索引和坐标，不加载模型或数据。通过标志为 `POINTNET2 GPU FPS AND GATHER PASSED`。

### KNN_CUDA 源码构建与分组检查

2027-01-01 原版 0.2 wheel 下载地址返回 404。改用 [unique1i/knn_cuda 的固定提交](https://github.com/unique1i/knn_cuda/tree/8b21dbfc86988f56588a5ed8ca3cc354122c5656)。其 knn.cpp 和 knn.cu 与 619617b 对比无差异，无法证明与历史 wheel 完全一致。保留原 CUDA 文件和 Python 的索引转换，更新 C++ 接口、增加尺寸检查，把即时编译改成预先编译。本地版本为 0.2+m3dm.8b21dbf.1。该扩展针对 Linux x86_64、PyTorch cu126 和 sm_89，在自己的环境中使用。

已有源码时跳过克隆。脚本仅从 Git 对象库读取四个指定文件并核对对象编号，不需要检出工作树，不运行第三方 setup.py 或仓库内的 ninja。与 PointNet2 共用工具链配置，隐藏 GPU 并限制编译并发。构建成功后打印路径及 SHA256，尚未安装。

```bash
git clone --no-checkout https://github.com/unique1i/knn_cuda.git "$HOME/m3dm_setup/KNN_CUDA"
python -B scripts/build_knn.py
```

看到 `KNN_CUDA WHEEL BUILD AND LOAD PASSED` 后核对安装包路径和 SHA256，使用 `python -m pip install --no-index --no-deps` 加该完整路径安装。确认物理卡 1 可用后再运行以下单卡测试。它会检查 1 和 128 个近邻、N=k、平距时的顺序、索引和中心化坐标，成功标志为 `KNN_CUDA AND M3DM GROUP PASSED`。最后一条权重检查需要三份文件已经到位。

```bash
python -m pip check
python -B scripts/check_knn.py --gpu 1
python benchmark/check_weights.py --weights-only
```

## 3. 先检查环境，再测两个极端输入

离线包已有下列两个 CPU 审计目录。自行预处理时才需运行前两行重建。可在无 GPU 时运行后两行，使用真实权重、CPU 贪心 FPS 和精确近邻代替 CUDA 算子，验证建库、决策层融合、预测与指标计算。CPU 测试不保存成绩。

```bash
python benchmark/protocol.py --out results/cpu_bagel
python benchmark/protocol.py --dataset eyecandies --out results/cpu_candycane
python benchmark/check_weights.py --audit results/cpu_bagel
python benchmark/check_weights.py --dataset eyecandies --audit results/cpu_candycane
```

服务器上执行以下命令。check 检查文件、模块可见性和 CUDA 可用性。smoke 才实际调用 CUDA，使用 3 张正常训练图及正常、异常各 1 张测试图，测 0% 和 90%。失败先查环境和具体样本，保留异常信息。

```bash
python benchmark/run_m3dm.py --mode check --audit results/cpu_bagel --out results/check_bagel
python benchmark/run_m3dm.py --mode check --dataset eyecandies --audit results/cpu_candycane --out results/check_candycane
python benchmark/run_m3dm.py --mode smoke --audit results/cpu_bagel --out results/smoke_bagel
python benchmark/run_m3dm.py --mode smoke --dataset eyecandies --audit results/cpu_candycane --out results/smoke_candycane
```

## 4. 正式评测

```bash
python benchmark/run_m3dm.py --mode run --audit results/cpu_bagel --out results/run_bagel
python benchmark/run_m3dm.py --mode run --dataset eyecandies --audit results/cpu_candycane --out results/run_candycane
```

- 按作者三分支 + UFF + 多记忆库配置运行。正常训练集每类仅 fit 一次。保留上游 `count > 400` 停止逻辑，bagel 使用 244 张，CandyCane 使用 401 张。保留原标准化、抽样规模及 train/eval 状态。每组开始前恢复建库后的随机数状态与模型缓冲区，清空预测列表，并对第一张原图重复预测检查一致性。
- 默认先测 0%，再测 10%、30%、50%、70%、90%，各用 42、43、44 三个种子，合计 16 组。比例和种子是待确认的实验设置。只要基线时加 `--ratios 0`。显式传入 `--audit` 会逐图比对标签、保留点数和有效掩码指纹。记录实际不同的 FPS 中心数，少于 128 点或出现非有限预测即停止。不得只对成功样本算分。
- 只把同时有 `COMPLETE` 且内容为 `run` 的结果当作正式运行。查看 `plan.json` 中的类别、配置、版本和权重哈希，`fit.json` 中的库尺寸，逐图 CSV 中的分数和中心数，以及 `metrics.csv`、`summary.csv` 和 `scores.png`。I-AUROC、P-AUROC、AUPRO（FPR 上限 0.3）均按 0～1 保存。先在同一种子下等权平均类别，再统计种子均值与样本标准差。变化量为相对本次 0% 的百分点差，单个种子的标准差留空。
- 十类数据齐备后，对同一数据集的审计和正式命令都加入 `--classes all --root 预处理根目录`，指定新的输出和审计目录。单类结果不能与论文十类均值直接比较。
