# 发布模型

- `activation_probe/l1_predictors/activation_probe_l1_artifact.pt`：输入文本的 L1 线性预测头。
- `activation_probe/binary_routers/activation_probe__l1_positive_vs_all_negative_artifact.pt`：按预测 L1 选择的异常二分类头。
- `policy_hypernet/output_representation__policy_hypernet_artifact.pt`：聚合损失权重 0.3、来源平衡训练的 Policy HyperNet。

三个文件均为冻结分类头，不包含骨干。配套骨干为 Qwen3-4B-Instruct-2507，路径在初始化时传入。
