# Python 检测接口

`initialize` 加载并复用进程内模型；三个检测函数均返回统一的 `status`、`task_id`、`api_name`、`data`、`error` 结果。成功时 `data.results` 按输入顺序返回，失败时查看 `error`。

```python
from interface.api import initialize, explicit_risk_screening, neuron_activation_detection, policy_conditioned_detection

initialize(
    backbone_model_path="/path/to/Qwen3-4B-Instruct-2507",
    output_backbone_model_path="/path/to/Qwen3-4B-Instruct-2507",
    backend="transformers",
)
result = neuron_activation_detection(task_id="task-1", texts=["Hello, good morning."])
```

| 函数 | 参数 | 样本结果 |
| --- | --- | --- |
| `explicit_risk_screening` | `task_id, texts` | `index, decision, unsafe, score, hit_count, candidate` |
| `neuron_activation_detection` | `task_id, texts` | `index, decision, unsafe, predicted_l1_id, harm_category_L1` |
| `policy_conditioned_detection` | `task_id, texts, policies=None` | `index, decision, unsafe, score, matched_policy, category` |

每次输入 1–30 条非空文本，`task_id` 使用字母、数字、下划线及连字符，最长 128 字符。检测不接收真实标签。省略 `policies` 使用四个默认 L1 policy；自定义字符串保持原样，输出命中的原始字符串。

`initialize` 的 `model_bundle_root` 默认为 `Models/activation_probe`，`output_artifact_path` 默认为 `Models/policy_hypernet/output_representation__policy_hypernet_artifact.pt`。可设置 `device`、`dtype`、`output_batch_size`，后端为 `transformers` 或 `vllm`。分类头使用保存的阈值，接口不要求输入文件校验值。

同一进程初始化后复用模型。Transformers 支持分别初始化两个神经接口并共享兼容骨干；vLLM 联合使用时在同一次初始化中传入两个骨干参数。只用关键词时无需初始化 GPU 模型。

HTTP 集成方可直接使用 `interface/http_client.py`，先调用 `initialize(base_url=...)`，再调用同名的三个检测函数。完整返回字段以 `contracts.py`、`services.py` 的实现为准。
