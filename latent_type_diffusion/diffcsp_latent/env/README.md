# DiffCSP 环境（产生 RESULTS.md 时所用）

按 DiffCSP 官方 README 的版本安装：python 3.8.13、torch 1.9.0+cu111、torch-geometric 1.7.2、torch-scatter 2.0.8、torch-sparse 0.6.12、pytorch-lightning 1.3.8、torchmetrics 0.4.1、hydra-core 1.1.0、omegaconf 2.1.0、pymatgen 2023.8.10、pyxtal 0.5.9、smact 2.5.5、matminer 0.9.0、wandb 0.12.21。

torch 1.9 可以直接在 RTX 4090 上运行：wheel 里没有 sm_89，但 sm_86 的二进制与之兼容。

`constraints.txt` 是安装时用的约束文件，安装命令示例：`pip install --no-input -c constraints.txt <包>`。

几处必须固定的版本：

| 现象 | 处理 |
|---|---|
| `omegaconf==2.1.0` 装不上（pip ≥ 24.1 拒绝它的旧式元数据） | 环境内的 pip 降到 24.0 |
| pyxtal 拉取 pyshtools 4.11，源码编译失败 | 固定 `pyshtools==4.10.4` |
| `import wandb` 报 `sentry_sdk has no attribute Hub` | 固定 `sentry-sdk<2` |
| matminer 报 `safe_load() has been removed` | 固定 `ruamel.yaml<0.18` |
| 训练时 wandb 尝试联网 | 命令行加 `logging.wandb.mode=offline` |
