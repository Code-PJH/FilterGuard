# Activation Probe 训练实现

`l1_query_only_heads.py` 提供多层特征提取、归一化、L1 线性头训练及 dev 搜索。`predicted_l1_binary_router.py` 提供四个 L1 二分类头的训练、阈值选择和冻结头评分。编排入口位于 `scripts/training/train_activation_probe.py`。
