# PUFM 代码版本

| 实验 | 源码 | 版本依据 |
|---|---|---|
| PU1K 4× 从头训练 | [训练入口](pu1k-4x-EmMVH1/src/train_pufm.py) · [数据加载](pu1k-4x-EmMVH1/src/dataset/dataset.py) · [模型](pu1k-4x-EmMVH1/src/models/diffusion.py) | 取自运行目录的 src 快照。三份文件的服务器原件均与本次训练保存的 SHA-256 一致。 |
| 自训练第 500 轮评估 | [运行命令及验证](pu1k-4x-EmMVH1/eval500-mcjRQb/) | 保留该次命令和验证脚本。当前 eval_pufm.py 的校验值与历史记录不同。 |
| 官方权重 4× 复现 | [指标脚本与原始备份](reproduction-20261215/) | .original 文件是命令行适配前的备份。 |
| 原始项目工作区 | [参考源码](reference-main/) | 当前保留版本，仅供对照。 |
| pufm-S0jStOrc | [基准评估源码](../../benchmark/src/pufm/) | 与第 500 轮训练分开记录。 |

各目录中的 ORIGINAL.sha256 记录脱敏前的原文件摘要。公开副本将用户主目录替换为 /home/USER，将 GPU UUID 替换为设备号 0。运行前请按环境修改路径与设备，并准备数据集和 CUDA 扩展。
