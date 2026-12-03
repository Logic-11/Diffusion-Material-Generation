# SiC 超胞与空位泛化实验

第一项实验用 `diffusion_mattergen_gemnet_triplet` 学习 63 原子 3C-SiC 单空位构型，在 215 原子单空位上测量去噪能力。两个尺寸都有 Si 空位和 C 空位。确定模型和评估口径后，再测双空位和三空位。该模型的训练目标是元素、坐标与晶格去噪，TGAP 的能量和力用于描述样本。

## 数据位置

| 位置（相对本目录） | 内容与用途 |
|---|---|
| `raw/dataset-SiC-TGAP.xyz` | 原始扩展 XYZ，3,000 帧、17 种 `config_type`。包括 3C 体相、点缺陷、声子、熔体、非晶、单质及小分子等。`frame_id` 从 0 开始。 |
| `reference/sic_analysis/` | 全库分类统计、544 帧的筛选表、合并 extxyz 和逐帧 CIF。含 50 个畸变体相、294 个单空位、100 个双空位、100 个三空位。 |
| `synthetic/data/` | 从一个理想 64 原子常规超胞得到的 51 个 CIF。完整母体 1 个，单空位 20 个，双空位 30 个。`metadata.csv` 记录删除位点和双空位距离，其路径以 `synthetic/` 为基准。用于几何对照；同一子晶格的单空位可对称等价。 |
| `benchmarks/legacy/sic_diffcsp_splits/` | 旧实验的 134/34/126 帧。前两组在相同 `sub_config` 内按帧随机抽取，215 原子组全部留出。CSV 有能量及力摘要。逐原子力和原始能量可按帧号从 `raw/` 读取。 |
| `benchmarks/vacancy_size/frames.csv` | 新实验总索引，每行记录原始帧号、CIF 路径、用途、划分、原子数和实际缺失数。CIF 路径以 `SiC-project/` 为基准。旧分析中三空位文件夹名称的 Si/C 缺失数写反，使用本表的 `missing_Si`、`missing_C`。 |
| `benchmarks/vacancy_size/model_csv/` | 单空位的 `train.csv`、`val.csv`、`test.csv`，每行含唯一 `material_id`、完整 `cif` 和来源字段，可直接交给模型的 `data build`。 |
| `benchmarks/vacancy_size/n215.json` | 固定生成尺寸为 215 的采样设置。 |
| `scripts/` | 原始分析、合成空位、复现旧划分以及生成新基准的脚本。 |

## 第一项实验

| 用途 | 结构 | 帧数 | 设计 |
|---|---|---:|---|
| 训练 | 63 原子单空位 | 126 | 缺 Si、缺 C 各 63 帧，来自每种空位的 3 个扰动组。 |
| 验证与选模型 | 63 原子单空位 | 42 | 整组留出 `sSi_rat0.09`、`sC_rat0.09`，每组 21 帧。 |
| 最终尺寸外推测试 | 215 原子单空位 | 126 | 缺 Si、缺 C 各 63 帧。测试集只在选定模型和指标后使用。 |

留整组能减少同一扰动系列相邻帧跨训练和验证的影响。这些结构仍来自同一 3C 母相，验证结果只支持对留出扰动条件的判断。由 63 到 215 时，母胞尺寸由 64 增至 216，空位浓度由 1/64 降至 1/216，TGAP 的扰动设置也变化。因此应把结果报告为这组条件下的联合外推。

### 构建与训练

从仓库根目录运行。使用装有 torch、hydra-core、pymatgen 及模型依赖的 Python 环境，本机已验证 `dl_env` 可以导入这些包。

```powershell
conda activate dl_env
Set-Location diffusion_mattergen_gemnet_triplet
$bench = '../SiC-project/benchmarks/vacancy_size'
python -B -m data build "$bench/model_csv" --output "$bench/cache"
if ($LASTEXITCODE -ne 0) { throw 'SiC cache build failed' }
python -B -m data inspect "$bench/cache"
```

核对 `train/val/test` 帧数为 `126/42/126`，各划分的最小和最大原子数分别都应为 `63/63/215`。已存在且校验通过的缓存可直接用于下次训练。重建时选新目录。若要复现 CSV，可从仓库根目录执行 `python SiC-project/scripts/prepare_triplet.py --output SiC-project/benchmarks/vacancy_size_v2`。

先走一个训练步，确认本机显存、优化器与 checkpoint 写入可用。下列命令接在上面的模型目录中运行。该短跑使用较小网络，生成的 `latest.pt` 仅用于联调。

```powershell
python -B scripts/train.py "data.input=$bench/cache" data.batchsize=1 trainer.max_steps=1 trainer.max_epochs=1 model.denoiser.hidden_dim=32 model.denoiser.num_radial=16 model.denoiser.num_layers=1 model.denoiser.num_spherical=3
```

随后在 GPU 上运行第一版从头训练的基线。以下 50 个 epoch 为起始预算，每个 epoch 用留组验证集选 `best.pt`。保留 `statistic.json` 和 Hydra 配置；复核时更换 `trainer.seed` 重复实验。

```powershell
python -B scripts/train.py "data.input=$bench/cache" data.batchsize=1 trainer.max_epochs=50 trainer.check_val_every_n_epoch=1 trainer.lr_scheduler_monitor=loss_val
```

当前模型目录中未发现该实现的已训练权重，训练脚本会新建模型。若另有匹配的 triplet checkpoint，可先冻结权重测零样本结果；要做微调，需在训练入口显式加载兼容权重、允许梯度更新并新建优化器，同时记录预训练数据是否含测试来源。

### 评估与后续任务

1. **先测参考结构去噪。** 用同一 checkpoint，对 63 原子验证集和 215 原子测试集的参考结构分别加噪，固定噪声时间（如 0.1、0.5、0.9）和种子，按空位元素、扰动组报告。模型 `compute_loss(batch, t=...)` 返回 `loss_coord`、`loss_atom`、`loss_lattice`。默认按晶体累加原子项，若逐帧计算，将前两项各除该帧原子数，晶格项保持原口径。先在每组内汇总再比较，报告不同种子的波动。模型的总训练损失也可单列。
2. **再测固定尺寸生成。** 在模型目录执行下列命令，替换为实际运行目录。仅用训练集默认统计采样会得到 63 原子；`--statistic` 接受下方预设尺寸文件，晶格密度先验仍取自 checkpoint。先以 `-b 1` 检查 215 原子的显存开销。

   ```powershell
   python -B scripts/generate.py --checkpoint 'output/<日期>/<运行目录>/best.pt' --statistic "$bench/n215.json" -n 4 -b 1 -o ../SiC-project/runs/generated_215_pilot
   ```

   报告所有尝试的生成成功率、仅含 Si/C 的比例、命中 Si107C108 或 Si108C107 的比例，以及每原子体积、最近邻距离和 Si–C 配位分布。对组成符合的候选，将周期晶胞与理想 3C 超胞对齐，做元素分辨的一对一位点匹配，统计空位、错占位和间隙原子。用验证数据确定匹配容差，同时报告匹配失败的比例。现有采样器只指定原子总数，指定缺哪种元素或缺在哪个位点需要另加条件约束。
3. **测试缺陷复杂度。** 固定模型，依次评估 215 原子单空位、214 原子 Si–C 双空位（100 帧）和 213 原子三空位（缺 2Si+1C、缺 1Si+2C 各 50 帧）。三者来自 216 位点母胞，可与小胞到大胞的实验分开报告。双、三空位在总索引中标为 `challenge`，保留至模型选定以后。50 个畸变 64 原子体相可作局部配位参考。
4. **构造可控的超胞对照。** 从 8 原子 3C 常规胞分别扩成 2×2×2、3×3×3，保持相同晶格常数、应变和位移扰动协议，再在对应 Si 或 C 子晶格删一个原子。记录母胞 ID、超胞矩阵、原始位点、删除元素和扰动种子。同一母体的所有派生物归同一划分，完美母胞的对称等价空位合并统计。复制已有单空位胞会同时复制缺陷，应作为固定浓度的另一项对照。完美周期超胞经过默认预处理可能还原成原胞；进行此项测试时应使用保留超胞的预处理并逐帧核对位点数。现有 51 个理想几何构型可校验位点匹配。

TGAP 中含明显受力的扰动结构。形貌或配位匹配率只能衡量结构生成表现；若研究问题延伸到稳定性或缺陷形成能，需要用一致的弛豫方法、母胞参考能及元素化学势另行计算。
