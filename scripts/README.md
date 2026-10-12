# 脚本

`training/` 提供 Activation Probe 训练、输出表征缓存及加权 HyperNet 训练。`evaluation/filterguard/evaluate.py` 用冻结模型测试三个正式接口。

脚本只编排流程，方法实现位于 `src/filterguard/`。输出目录由调用方指定，不保存原始样本文本。
