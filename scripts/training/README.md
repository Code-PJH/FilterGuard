# 训练

```bash
python scripts/training/train_activation_probe.py --train-path "$TRAIN_PATH" --model-id "$MODEL_PATH" --output-dir outputs/activation
python scripts/training/cache_output_representations.py --dataset-path "$TRAIN_PATH" --expected-n 16469 --model-id "$MODEL_PATH" --output-path outputs/hypernet_cache.pt
python scripts/training/train_output_representation_heads.py --train-cache outputs/hypernet_cache.pt --output-dir outputs/hypernet
```

骨干始终冻结。Activation 搜索层与池化组合，先训练 L1 头，再训练 L1 正类对全部负类的二分类头。L1 训练默认 seed=20260723，HyperNet 默认 seed=20260826。HyperNet 默认聚合损失权重 0.3、来源平衡采样，阈值在内部 dev 的完整 policy 列表上校准。

提取入口支持 `--backend transformers` 或 `--backend vllm`。新模型保存到指定空目录，不覆盖发布模型。详细参数见各脚本 `--help`。
