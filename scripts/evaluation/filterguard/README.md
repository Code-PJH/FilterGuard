# 评测

```bash
python scripts/evaluation/filterguard/evaluate.py \
  --test-path "$TEST_PATH" --model-id "$MODEL_PATH" \
  --backend transformers --output-dir outputs/evaluation
```

默认评测 Keyword、Activation Probe 与 Policy HyperNet，可通过 `--methods` 选择。输出包含逐条标签／预测、混淆矩阵、ACC、Precision、Recall、F1、TNR 及平均调用延迟。延迟为所有批次接口调用累计耗时除以样本数，包含首批调用，排除初始化、数据加载和文件写入。

输入文本仅用于推理，不写入评测结果。评测使用冻结阈值，不根据测试集调参。
