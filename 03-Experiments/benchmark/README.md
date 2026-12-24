# 无噪声评估代码

[训练入口](train_model.py) · [评估入口](evaluate_model.py) · [指标计算](point_metrics.py) · [运行脚本](run_model.sh)

| 实验目录 | 模型定义 | 结果 |
|---|---|---|
| pufm-S0jStOrc | [PUFM](src/pufm/models/diffusion.py) | [评估表](../PUFM/evaluation.md) |
| pufmpp-Jvt2o8So | [PUFM++](src/pufmpp/models/rin.py) · [兼容加载器](compat/pufmpp_patch/patch_dataset.py) | [评估表](../PUFM++/evaluation.md) |
| pdans-xfk1KhMY | [PDANS](src/pdans/pointnet2/models/pointnet2_with_pcld_condition.py) · [许可证](src/pdans/LICENSE) | 仅收录参考源码 |

这里保存服务器现有的评估工程源文件。各次运行没有完整的独立源码快照，不能据此断言历史代码逐字一致。PUFM++ 兼容目录的 reproduce.py 与旧 SHA256SUMS 记录不同。ORIGINAL.sha256 保存本次导出前的摘要。公开副本中的服务器主目录使用 /home/USER 占位。运行环境、依赖二进制、点云和权重另行准备。
