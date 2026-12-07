# 隐空间元素扩散（latent_type_diffusion）

把晶体生成扩散模型里的**元素类型通道**，从 100 维 one-hot 上的高斯 DDPM，换成一个小 VAE 的 **8 维连续隐空间**上的 DDPM。晶格、分数坐标和去噪网络（CSPNet，一个周期 GNN）都不变。

对应 `diffusion_mattergen/TODO.md` 第 2 条"用 VAE 将元素种类转到隐空间"。代码基于两个公开模型：
- **DiffCSP**（jiaor17/DiffCSP，NeurIPS 2023）
- **DiffCSP++**（jiaor17/DiffCSP-PP，ICLR 2024，带空间群约束）

本目录只放**新增和修改的文件**，按原仓库的相对路径组织，覆盖回原仓库即可使用。主要结果和大文件位置见 [RESULTS.md](RESULTS.md)。

## 0. 从哪里开始看

1. [RESULTS.md](RESULTS.md)：先看结论和对比表。
2. `diffcsp_pp_latent/diffcsp/pl_modules/diffusion_latent_type.py`：主要成果。阅读时可对照 DiffCSP++ 原版的 `diffusion_w_type.py`，改动只在元素通道。
3. `diffcsp_pp_latent/patches/cspnet.py.diff`：对 GNN（CSPNet）的唯一改动，共 2 行。
4. 本文第 4 节：已知局限，以及接下来值得做的实验。

## 1. 目录

```
latent_type_diffusion/
├── README.md / RESULTS.md
├── diffcsp_pp_latent/          隐空间元素版 DiffCSP++（主要成果）。路径与 DiffCSP-PP 仓库相同
│   ├── diffcsp/run_pp.py                     官方 run.py 的副本，只修了一处语法错误（见 patches/run_pp_vs_run.diff）
│   ├── diffcsp/pl_modules/diffusion_latent_type.py   CSPLatentDiffusion：只改元素通道，含 Wyckoff 轨道绑定
│   ├── diffcsp/pl_modules/type_vae.py        冻结的 VAE（FrozenTypeVAE），从 vae_state.pt 加载
│   ├── diffcsp/pl_modules/cspnet.py          修改：加参数 type_dim（默认 100，与原版相同）
│   ├── conf/model/diffusion_latent_type.yaml
│   ├── scripts/{preprocess_pp, latent_stats_pp, loss_terms_pp, sg_check, ckpt_check}.py
│   ├── pipeline/{train_and_eval.sh, calibrate_cost_type.sh, summarize.py}
│   ├── patches/{cspnet.py.diff, run_pp_vs_run.diff}
│   └── env/{install_env.sh, requirements_pip.txt}
├── diffcsp_latent/             DiffCSP 上的同一方案（选项 A）。路径与 DiffCSP 仓库相同
│   ├── diffcsp/pl_modules/{diffusion_latent_type, type_vae, cspnet}.py
│   ├── conf/model/{diffusion_latent_type, type_vae}.yaml
│   ├── scripts/{eval_type_vae, export_vae_state, loss_terms, run_seeded, preprocess_mp20, elem_dist}.py
│   ├── pipeline/train_and_eval.sh
│   ├── patches/cspnet.py.diff
│   └── env/{README.md, constraints.txt}
├── evaluation_pipeline/        统一评估流程：valid / unique / novel / CHGNet 松弛 / E_hull（见其 README）
├── weights/type_vae_d8/        元素 VAE（d=8）：vae_state.pt（246 KB）、两份 latent stats、load_example.py
└── licenses/                   DiffCSP 和 DiffCSP++ 的 MIT 许可证
```

## 2. 方法要点

1. **元素 VAE**（选项 A：编码器只看元素本身）
   - 结构：one-hot(a_i) → MLP（隐藏层 128 维，2 层，SiLU）→ (μ, logσ²) ∈ R⁸；解码器结构对称。
   - 损失：CE + β·KL，β = 0.01。在 MP-20 上用 CPU 训练 60 个 epoch，约 9 分钟。
   - 训练集中的 88 种元素用 μ 解码全部正确，测试集准确率为 99.997%。
   - 详细数据：`weights/type_vae_d8/vae_eval.json`。
2. **扩散的输入**
   - z₀ 取后验均值 μ，再按训练集原子**逐维标准化**（latent stats）。
   - 不用单一标量缩放，因为 8 维中有 3 维接近塌缩（标准差 0.015–0.10）。
   - 前向加噪：z_t = √ᾱ_t·z₀ + √(1−ᾱ_t)·ε。CSPNet 输入和输出 d=8 维，损失为 MSE(ε̂, ε)，乘以 `cost_type`。
3. **采样**：z_T ~ N(0, I)，与晶格、坐标在同一个循环里去噪；最后反标准化，经 VAE 解码器取 argmax 得到元素。
4. **DiffCSP++ 中的 Wyckoff 绑定**
   - 编码器只看元素，所以同一 Wyckoff 轨道上原子的 z₀ 自动相同。
   - 因此可以原样沿用 DiffCSP++ 对 one-hot 的绑定方式：
     - 噪声按轨道代表原子采样；
     - 预测在轨道内取平均；
     - 每一步后按代表原子重新取值（`project_latent = z[anchor_index]`）。
5. **对 GNN 的改动**：CSPNet 只加了一个参数 `type_dim`，类型头输出 d 维。节点嵌入的输入维度本来就由配置里的 `max_atoms` 决定，这个名字有误导性，实际是输入类型维度。
6. **cost_type**
   - 用短训练标定：原版和隐空间版各跑 1000 步，比较元素项每一维 MSE 的比值，取 20 ÷ 比值。
   - 结果：DiffCSP 上为 7，DiffCSP++ 上为 4。
   - DiffCSP 上另训练了 cost_type=1.5 作对照。

## 3. 使用方法

命令中的 `<...>` 是占位符。所有命令都可以非交互运行，长任务请放在 tmux 里，并加上 `< /dev/null`。

### 3.1 隐空间 DiffCSP++

```bash
# (1) 获取官方代码，建环境（约 6 GB）
git clone https://github.com/jiaor17/DiffCSP-PP.git <DIFFCSP_PP> && cd <DIFFCSP_PP>
bash <THIS>/diffcsp_pp_latent/env/install_env.sh <ENV_PREFIX>
conda activate <ENV_PREFIX>

# (2) 覆盖本目录的文件；按原仓库的 .env.template 写 .env
cp -r <THIS>/diffcsp_pp_latent/{diffcsp,conf,scripts,pipeline} .
mkdir -p latent_type && cp <THIS>/weights/type_vae_d8/{vae_state.pt,latent_stats_diffcsp_pp.pt} latent_type/
printf 'PROJECT_ROOT="%s"\nHYDRA_JOBS="%s/runs"\nWANDB_DIR="%s/wandb"\nUSE_WANDB_LOGGING=0\n' "$PWD" "$PWD" "$PWD" > .env

# (3) 一次性对称性预处理（约 40 分钟 CPU，写出 data/mp_20/*_sym.pt，共约 500 MB）
python scripts/preprocess_pp.py data=mp_20 data.preprocess_workers=8

# (4) 训练 + 训练后流程（损失占比 → 生成 10000 个样本 → 空间群检查 → 评估 → SUMMARY.md）
#     单张 RTX 4090 约 20 h（71 s/epoch），之后约 2.5 h；中断后重跑同一条命令即可续训
tmux new -d -s latentpp "EVAL_PIPELINE=<THIS>/evaluation_pipeline N_RELAX=200 bash pipeline/train_and_eval.sh < /dev/null"
```

单独的步骤：

```bash
# 训练（单卡；必须设置 expandable_segments，否则约第 25 个 epoch 会因显存碎片 OOM）
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; python diffcsp/run_pp.py data=mp_20 model=diffusion_latent_type expname=<NAME> logging.wandb.mode=offline hydra.run.dir=<RUN_DIR> train.pl_trainer.devices=1 logging.val_check_interval=1 train.model_checkpoints.every_n_epochs=25
# 生成：官方脚本，20 × 500 = 10000 个样本，模板种子 9999；MODEL_DIR 里需要 *.ckpt 和 hparams.yaml
python scripts/generation.py --model_path <MODEL_DIR>
# 空间群一致率（CPU，约 30 秒）
python scripts/sg_check.py <MODEL_DIR>/eval_gen.pt data/mp_20/train_sym.pt <OUT_PREFIX> --symprec 0.01 0.1
# 各损失项占比（验证集前 30 个 batch，种子 0）
python scripts/loss_terms_pp.py <MODEL_DIR> 30 0
# 评估（见 evaluation_pipeline/README.md）
N_RELAX=200 bash <THIS>/evaluation_pipeline/run_eval.sh <NAME> diffcsp <MODEL_DIR>/eval_gen.pt <OUTROOT>
# 重新标定 cost_type（约 30 分钟 GPU）
bash pipeline/calibrate_cost_type.sh
```

### 3.2 隐空间 DiffCSP（选项 A）

```bash
git clone https://github.com/jiaor17/DiffCSP.git <DIFFCSP> && cd <DIFFCSP>   # 环境见 diffcsp_latent/env/README.md
cp -r <THIS>/diffcsp_latent/{diffcsp,conf,scripts,pipeline} .
mkdir -p latent_type && cp <THIS>/weights/type_vae_d8/{vae_state.pt,latent_stats_diffcsp.pt} latent_type/
# .env 按 .env.template 写：export PROJECT_ROOT="<DIFFCSP>"  export HYDRA_JOBS="<DIFFCSP>/runs"  export WABDB_DIR=...
PYTHONPATH=. python scripts/preprocess_mp20.py 8   # 一次性图预处理，约 26 分钟；也可以第一次训练时自动生成
tmux new -d -s latent "EVAL_PIPELINE=<THIS>/evaluation_pipeline bash pipeline/train_and_eval.sh < /dev/null"
#   训练约 3.3 h（1000 epoch）；生成 10000 个样本约 45 min；EXTRA_TRAIN_ARGS=model.cost_type=1.5 可换 cost_type
#   STEPS=vae,train,gen,eval 会先重新训练 VAE
```

### 3.3 只用 VAE

`python weights/type_vae_d8/load_example.py` 只依赖 torch，演示元素 ↔ 标准化隐向量的往返。

在两个仓库里，都用 `FrozenTypeVAE.from_file("vae_state.pt")` 加载 VAE。`diffcsp_latent/scripts/export_vae_state.py` 可以把新训练的 Lightning ckpt 导出成同样的格式。

## 4. 与官方设置的差别

都通过命令行参数实现，官方配置文件除了新增的 yaml 都没有改动。

| 项目 | 官方 | 这里 | 原因 |
|---|---|---|---|
| 元素通道 | 100 维 one-hot 的 DDPM，`cost_type: 20` | 8 维隐空间的 DDPM，`cost_type` 为 4（DiffCSP++）或 7 / 1.5（DiffCSP） | 本项目的改动 |
| GPU | DiffCSP++ 配置为 `devices: 8` | 1 张 RTX 4090 | 每张卡的 batch 都是 256。若官方是 8 卡 DDP，有效 batch 为 2048，这里是 256 |
| DiffCSP++ 的验证频率 | `val_check_interval: 1000`（epoch） | 每个 epoch | 官方设置下，ReduceLROnPlateau 在 PL 2.0.3 中第 1 个 epoch 结束时就报错 |
| DiffCSP++ 的 ckpt | 每 250 个 epoch | 每 25 个 epoch | 中断时少损失进度 |
| DiffCSP++ 的训练入口 | `diffcsp/run.py` | `diffcsp/run_pp.py` | 官方 `run.py` 给 `ModelCheckpoint` 重复传入 `monitor=` 和 `mode=`，在 Python 3 中是语法错误 |
| 显存分配 | 默认 | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | 避免显存碎片导致的 OOM，不影响计算 |
| 预处理进程数 | 30 | 8 | 服务器只有 10 个 CPU 核 |
| wandb | online | offline | |
| DiffCSP 生成 | 不设随机种子 | `scripts/run_seeded.py` 先设种子，再运行原脚本 | 结果可复现 |

其余保持官方设置：Adam lr 1e-3；ReduceLROnPlateau；梯度裁剪（DiffCSP++）；训练种子 42；1000 个 epoch；DiffCSP++ 生成 step_lr 1e-5。

**取哪个 ckpt**：DiffCSP 保留验证损失最低的 ckpt（这里都在第 819 个 epoch），DiffCSP++ 用最后一个 epoch 的 ckpt。

## 5. 已知局限

1. **元素损失项的占比远高于原版。**
   - 隐空间 DiffCSP++ 为 52%，DiffCSP 上 cost_type=7 时为 25%；原版 DiffCSP 是 6%。
   - 原因：用 1000 步短训练标定 cost_type，低估了收敛时隐空间 MSE 与 one-hot MSE 的比值。
   - DiffCSP++ 的晶格损失约为 DiffCSP 的 1/20，所以这个占比会被放大，两个框架之间不能直接比。
   - 成分合法率没有因此下降（DiffCSP++ 的 comp 为 85.9%，是所有模型中最高的）。可能的代价是新颖率偏低，但还没有验证。
2. **都只训练了一次，生成也只用一个种子**（DiffCSP++ 例外，见下）。
   - DiffCSP 上有过 3 个种子的结果：种子之间的差异常常大于模型之间的差异。
   - DiffCSP++ 只有一个模板种子（9999），而且**没有训练原版 DiffCSP++ 作对照**。所以 DiffCSP++ 和 DiffCSP 之间的差异，不能归因于隐空间元素表示。
3. **DiffCSP++ 训练中断过两次，都是断点续训**（第 25 个 epoch 显存不足；第 647 个 epoch 关机，从第 624 个 epoch 的 ckpt 续训）。超参数没有改变，但结果不能逐位复现。
4. **DiffCSP++ 无条件生成用的是训练集的对称性模板**（空间群、Wyckoff 位置、原子数）。所以对称性不是模型生成的，空间群一致率只衡量"生成的结构是否满足模板的对称性"。
5. **`sg_check.py` 只比较空间群号**，不检查子群和超群关系。结果也受 symprec 影响，所以同时报告 0.01 和 0.1。
6. **VAE 有 3 维接近塌缩。** 逐维标准化会放大这几维，可能是隐空间元素 MSE 降不下去的原因之一。
7. **E_hull 用 CHGNet 计算**（与 MP DFT 的平均绝对误差为 0.032 eV/atom），只能用于相对比较。DiffCSP++ 只松弛了 200 个样本，置信区间很宽。
8. **晶胞约定不同。** DiffCSP++ 用 refine 后的惯用晶胞（训练集原子数 51.3 万，DiffCSP 是 28.3 万），跨框架比较时要注意。

**接下来值得做的实验**（都还没有做）：
1. 训练原版 DiffCSP++（one-hot，cost_type=20）作对照，约 22 小时 GPU。
2. 隐空间 DiffCSP++ 改用较小的 cost_type（如 1），分离元素权重对新颖率的影响。
3. 多个种子。
4. 选项 B：编码器看组成；与 Wyckoff 绑定天然兼容。
5. 选项 C：编码器看完整结构；需要在轨道内对 z 取平均，接口 `project_latent` 已经预留。

## 6. 来源与许可

- `diffcsp_latent/` 中的文件基于 **DiffCSP**（https://github.com/jiaor17/DiffCSP），MIT License，Copyright (c) 2023 Rui Jiao。见 `licenses/DiffCSP_LICENSE`。
- `diffcsp_pp_latent/` 中的文件基于 **DiffCSP++**（https://github.com/jiaor17/DiffCSP-PP），MIT License，Copyright (c) 2024 Rui Jiao。见 `licenses/DiffCSP-PP_LICENSE`。
- `evaluation_pipeline/cdvae_validity.py` 逐字复制自 DiffCSP 的 `scripts/eval_utils.py`。这些规则最早来自 CDVAE（https://github.com/txie-93/cdvae，MIT License）。
- 修改过的原文件只有 `cspnet.py`（两个版本各一份，见 `patches/`）。`run_pp.py` 是官方 `run.py` 的修正副本。其余文件都是新增的，文件头注明了 `[added]`。
