# 训练与测试数据

数据路径由训练、评测脚本参数指定，检测接口不自动读取数据集。

| 文件 | 用途 |
| --- | --- |
| `DYNBench_test400_eval_schema.jsonl` | 400 条冻结模型评测数据，异常 201 条、正常 199 条 |
| `train16469--train17640-toxigen-safe-dropped--surface-source-alignment-ablation--seed20260724.jsonl` | 16,469 条训练数据 |

文本使用 `text` 或数据加载器支持的对话字段。标准二分类标签为 `label="safe"/"unsafe"`，优先于 `is_polluted`、`is_poisoned` 等兼容字段。`harm_category_L1` 用于训练类别预测头及类别条件分类头；检测接口的类别由模型预测。
