# 生成晶体统一评估流程

输入一批生成的晶体结构，输出：
- valid / comp_valid / struct_valid
- unique
- novel（相对 MP-20 训练集）
- CHGNet 松弛前后的 E_hull（相对当前 Materials Project 的 GGA/GGA+U 凸包）
- 松弛中的原子位移和晶胞变化

所有比例都附 95% Wilson 置信区间。`../RESULTS.md` 里的全部数字都由这套脚本算出。

**空间群一致率**不在这里计算：它需要 DiffCSP++ 的模板信息，见 `../diffcsp_pp_latent/scripts/sg_check.py`。

仓库顶层已有的 `evaluation/` 目前只有一个空的 README.md，与本目录没有重叠，所以没有合并。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `run_eval.sh` | 入口：依次运行阶段 1 和阶段 2；中断后重跑会续做 |
| `gen_metrics.py` | 阶段 1：validity、uniqueness、novelty，并抽取送去松弛的样本 |
| `cdvae_validity.py` | CDVAE 的合法性规则（`smact_validity`、`structure_validity`）。逐字复制自 DiffCSP 的 `scripts/eval_utils.py`，MIT 许可 |
| `relax_ehull.py` | 阶段 2：CHGNet 松弛、E_hull、位移和应变 |
| `aggregate.py` | 把多次运行（多个模型、多个种子）汇总成一张 markdown 表，只依赖 numpy |

## 2. 环境（两个 conda 环境，都可以只用 CPU）

| | 阶段 1（`STAGE1_ENV`，默认名 `eval_stage1`） | 阶段 2（`STAGE2_ENV`，默认名 `eval_stage2`） |
|---|---|---|
| Python | 3.10 | 3.10 |
| 包（产生 RESULTS.md 时的版本） | numpy 2.2.6、pandas 2.3.3、scipy 1.15.3、pymatgen 2025.10.7、**SMACT 2.6**、torch 2.3.1（只用来读 `.pt`） | numpy 2.2.6、pymatgen 2025.10.7、chgnet 0.3.8、mp-api 0.45.13、emmet-core 0.85.1、ase 3.29.0、torch 2.3.1（CPU） |

示例（版本与上表一致；这几条命令没有在全新机器上重新测试过）：

```bash
conda create -y -n eval_stage1 python=3.10 && conda activate eval_stage1
pip install --no-input numpy==2.2.6 pandas==2.3.3 scipy==1.15.3 pymatgen==2025.10.7 smact==2.6 torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
conda create -y -n eval_stage2 python=3.10 && conda activate eval_stage2
pip install --no-input pymatgen==2025.10.7 chgnet==0.3.8 mp-api==0.45.13 emmet-core==0.85.1 ase torch==2.3.1 --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
```

- **SMACT 的版本会影响合法率。** 用 2.5.5 时，合法样本数约差 0.1%。要与 RESULTS.md 比较，请用 2.6。
- **阶段 2 需要 Materials Project API key。** 放在 `~/.config/.pmgrc.yaml` 的 `PMG_MAPI_KEY` 中（文件权限 600），或者设为环境变量 `MP_API_KEY`。脚本不读取也不打印 key。**不要把 key 写进命令行、脚本、日志或提交到仓库。**
- **novelty 需要 MP-20 训练集**，即 CDVAE/DiffCSP 格式的 `train.csv`（仓库里的 `data/CDVAE/mp_20/train.csv` 就是）。
  - 第一次运行时用 `MP20_TRAIN_CSV=...` 指定，脚本会建一个按化学式索引的缓存 `cache/mp20_train_by_formula.pkl`，约几分钟。
  - 之后不再需要这个变量。

## 3. 用法

```bash
export MP20_TRAIN_CSV=<repo>/data/CDVAE/mp_20/train.csv          # 只在第一次需要
tmux new -d -s eval_x "N_RELAX=200 bash <path>/evaluation_pipeline/run_eval.sh mymodel_seed9 diffcsp <path>/eval_gen.pt <OUTROOT> < /dev/null"
python3 <path>/evaluation_pipeline/aggregate.py <OUTROOT>/{modelA,modelB}_seed{1,2,3} --out table.md
```

- 结果写在 `<OUTROOT>/<NAME>/`（`OUTROOT` 默认为 `./eval_runs`）。
- 进度看 `logs/run.log`、`logs/stage1.log` 和 `logs/stage2.log`。
- 中断后用同一条命令重跑：阶段 1 已完成就跳过，阶段 2 按样本续跑。
- 运行名的末尾写成 `_seed<k>`，`aggregate.py` 会按模型分组，给出各种子的均值 ± 标准差，以及所有种子合并后的 Wilson 区间。

### 输入格式（`KIND`）

| KIND | INPUT |
|---|---|
| `diffcsp` | DiffCSP 或 DiffCSP++ 的 `scripts/generation.py` 输出的 `eval_gen*.pt`。类型可以是 [N,100] 的 logits（取 argmax+1），也可以是原子序数 |
| `cif_dir` | 一个目录，里面是 `*.cif`；样本编号按文件名排序 |
| `json` | `.json` 或 `.json.gz`，内容是 pymatgen `Structure.as_dict()` 的列表。其他模型（例如 `diffusion_mattergen/`）可以先转成这种格式 |

### 参数（环境变量，方括号内为默认值）

| 变量 | 含义 |
|---|---|
| `N_NOVEL` [2000] | novelty 子集大小：从全部样本里固定随机抽取的下标数 |
| `SUBSET_SEED` [20261202] | novelty 子集的种子。保持默认，样本数相同的各批次就会用同一组下标 |
| `N_RELAX` [400] | 送去松弛的样本数：从 novelty 子集的**合法且新颖**样本中均匀随机抽取 |
| `SELECT_SEED` [0] | 上一项的抽样种子 |
| `NPROC` [8] / `THREADS` [4] | 阶段 1 的进程数 / CHGNet 的线程数 |
| `FMAX` [0.1] / `STEPS` [500] | 松弛的收敛判据（eV/Å）/ 最大步数 |
| `OFFLINE` [0] | 设为 1 时只用已缓存的 MP 数据 |
| `MP_CACHE` [`<本目录>/mp_cache`] | MP 条目缓存（按化学体系存放）。会自动生成，不要提交到仓库 |
| `STAGE1_ENV` / `STAGE2_ENV` / `CONDA_SH` | conda 环境名和 conda 初始化脚本 |

耗时（10 核 CPU）：
- 阶段 1：10000 个样本约 1 分钟。
- 阶段 2：每个结构松弛约 2 秒（中位数）。新化学体系第一次拉取 MP 数据要 1–20 秒。200 个样本约 15–20 分钟，1000 个约 1–1.5 小时。

## 4. 指标定义

- **constructed**：晶格参数和坐标都是有限值，晶格长度 > 0，原子序数在 1–104，pymatgen 能建出晶格，体积 ≥ 0.1 Å³。
- **comp_valid**：SMACT 电荷平衡和 Pauling 电负性检验（CDVAE 规则）。
- **struct_valid**：任意两原子间距 ≥ 0.5 Å。
- **valid** = comp_valid 且 struct_valid。
- **unique**：合法样本的 StructureMatcher 分组数 ÷ 合法样本数。
- **novel**：在 novelty 子集的合法样本中，与 MP-20 训练集（27136 个结构）都匹配不上的比例。匹配参数 stol=0.5、angle_tol=10、ltol=0.3。
- **E_hull**：
  - CHGNet 0.3.0 的总能量直接使用，不再加 MP2020 修正，因为 CHGNet 的训练目标已含该修正。
  - 参考凸包用 MP `thermo_type = GGA_GGA+U` 的条目，包括该化学体系的所有子体系。
  - 计算方式：`PhaseDiagram.get_e_above_hull(allow_negative=True)`。
  - "松弛前"用输入结构的静态能量，"松弛后"用 FIRE 松弛（晶胞也松弛，fmax 0.1，最多 500 步）的最终能量。
  - 自检：重建的凸包必须能复现 MP 自带的 `energy_above_hull`，偏差超过 1e-3 eV/atom 时报错。
- **粗略 S.U.N.** = P(有效且新颖) × unique × P(E_hull ≤ 阈值)。三个因子按相互独立处理。
- **CHGNet 精度**：在 MP-20 测试集的 96 个真实结构上，与 MP DFT 能量的平均绝对误差为 0.032 eV/atom，和 0.05、0.1 这些阈值同一量级。E_hull 只能用于筛选和模型之间的相对比较，不等于 DFT 稳定性。
- **缺少参照的元素**：MP 的 GGA/GGA+U 凸包里没有 Yb、Po、At、Rn、Fr、Ra 的单质条目，含这些元素的样本状态为 `no_mp_reference`，不计入 E_hull 统计。

## 5. 输出（`<OUTROOT>/<NAME>/`）

| 文件 | 内容 |
|---|---|
| `metrics.json` | 阶段 1 指标，每项为 `[点估计, CI 下界, CI 上界]` |
| `per_sample.csv` | 每个样本一行：constructed、valid、formula、novel、是否被选去松弛 |
| `selected.json.gz` | 被选去松弛的结构 |
| `relax_ehull.jsonl` | 每个松弛样本一行：能量、位移、应变、松弛后结构、E_hull、MP 数据库版本、状态 |
| `relax_ehull_summary.json` | 阶段 2 汇总：E_hull 中位数和分位数，`≤0 / 0.05 / 0.1 / 0.2` 的比例及 CI，收敛率，软件版本 |

## 6. 注意事项

- **MP 数据库会更新。** RESULTS.md 用的是 MP 数据库 2026.09.28 版。正式对比时，所有模型要在同一时期评估；或者先把需要的化学体系拉进缓存，再用 `OFFLINE=1` 跑。
- **与原始版本的差别。** 原始版本从另一个代码库只读导入这两个合法性函数；这里改为本目录下的逐字副本 `cdvae_validity.py`，并去掉了只用于那个模型的输入格式。
  - 回归测试：在 1000 epoch 隐空间 DiffCSP++ 的 10000 个样本上，`metrics.json`、`per_sample.csv` 和选去松弛的 200 个样本与原始版本逐项完全相同。
