# PUFM 4× 无噪声测试

![结果](PUFM-4x.png)

第 500 轮使用同一个 PU1K 训练权重 final-epoch-500.pth。旧实验分别使用 PU-GAN 的第 2 轮和 PU1K 的第 1 轮权重。两组来自不同训练任务，不能单独归因于轮数。HD-avg 对应 HD_reference，未核实与论文口径相同。

[训练代码](../code/pu1k-4x-EmMVH1/src/) · [推理代码](../../benchmark/src/pufm/) · [测评脚本](../../benchmark/evaluate_model.py) · [汇总](summary.csv)

在原 pointcloud-repro 环境根目录，将 run.sh 放入新的输出目录后用 bash 执行。脚本中的 released 是输入选择开关。PU-GAN 按网格排序，以 21 加索引和 1021 加索引分别做泊松盘采样，生成 2048 点输入和 8192 点真值。PU1K 直接使用 2048 和 8192 点文件。切勿替换为其他预生成的 PU-GAN 点集。

新结果见 pugan.csv 和 pu1k.csv，旧结果带 -old 后缀。逐模型 CSV 保留原始单位。每个模型等权。原环境配置好后从根目录运行 runtime/python/bin/python3.9 - 新输出目录 < verify.py 可利用原有旧预测及新预测复核四项指标。未包含数据或权重。

权重 SHA256 为 4958cb8925fafdcfc448649b37ff8c578b788cbff4497926edf1573fb49598b6

evaluate_model.py SHA256 为 6d8b8e8bd442c3241ee1e5e2f13b80be5430fd257477392a37a515b66a90afc6
