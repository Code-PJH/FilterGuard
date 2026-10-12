# FilterGuard
> 本仓库非开发用仓库，我们按照输入、中间、输出侧仅保留了目前效果最好的方法，而基于中间神经元的Activation Probe是目前表现最佳的方法，后续若有更好的方法将同步更新。
> 当前对vllm进行了初步支持，但由于vllm自身精度问题会存在性能波动。由于算法需要访问模型内部信息，backbone模型需要针对性适配，目前只对Qwen3-4B-Instruct-2507进行了适配。
> 流程和性能方面的优化之后也会同步更新。

FilterGuard 提供训练数据与文本的异常识别能力，可通过 Python、CLI 或 HTTP 集成。包含三个独立检测接口：

| 接口 | 方法 | 返回内容 |
| --- | --- | --- |
| `explicit_risk_screening` | base Keyword 加权匹配 | 风险判定、分数、命中数量、候选标记 |
| `neuron_activation_detection` | Activation Probe，预测 L1 后使用 L1 正类对全部负类分类头 | 正常／异常判定、预测的 L1 类别 |
| `policy_conditioned_detection` | 加权 Policy HyperNet | 正常／异常判定、风险分数、命中的原始 policy |

每次调用接收 `task_id` 和 1–30 条 `texts`。神经方法使用本地 Qwen3-4B-Instruct-2507 骨干及仓库 `Models/` 中的冻结分类头，推理不需要真实类别标签。省略 `policies` 时使用训练时的四个 L1 policy。

## 安装与模型

参考环境为 Python 3.12.3、PyTorch 2.13.0（CUDA 13.0）、Transformers 5.17.0、datasets 4.1.0；核心依赖在 `pyproject.toml` 中固定。需要兼容的 NVIDIA 驱动及 CUDA GPU。基础关键词接口可在 CPU 上运行。

```bash
python -m pip install -e '.[ml]'
```

Backbone模型为 `Qwen/Qwen3-4B-Instruct-2507` 。
`Models/activation_probe/` 包含 L1 预测头和二分类头；`Models/policy_hypernet/` 包含聚合损失权重 0.3、来源平衡训练的 Policy HyperNet。骨干权重不包含在仓库中。使用源码目录或可编辑安装运行，确保 `Models/` 与 `interface/` 位于同一仓库根目录。

## Python 集成

```python
from interface.api import (
    initialize, explicit_risk_screening,
    neuron_activation_detection, policy_conditioned_detection,
)

model_path = "/path/to/Qwen3-4B-Instruct-2507"
initialize(
    backbone_model_path=model_path,
    output_backbone_model_path=model_path,
    backend="transformers",
)
keyword = explicit_risk_screening("task-1", ["Hello, good morning."])
activation = neuron_activation_detection("task-1", ["Hello, good morning."])
policy = policy_conditioned_detection("task-1", ["Hello, good morning."])
```

初始化一次后复用模型。只使用单个神经接口时，仅传入其对应的骨干参数；关键词接口无需加载骨干。默认头路径可通过 `model_bundle_root`、`output_artifact_path` 覆盖。自定义 policy 通过 `policies=[...]` 传入，返回命中的字符串与输入一致。完整调用约定见 [接口说明](interface/api/README.md)。

## vLLM 后端

```bash
python -m pip install -e '.[ml,vllm]'
```

Python API 保持相同签名，在初始化时设置 `backend="vllm"`：

```python
initialize(
    backbone_model_path=model_path,
    output_backbone_model_path=model_path,
    backend="vllm",
)
```

同时启用两个神经接口时使用上面的单次初始化，Activation Probe 先加载 vLLM 骨干，HyperNet 复用该骨干。Transformers 后端通过进程内模型池共享兼容的骨干，支持两个接口分别初始化。不同进程拥有独立模型实例。

vLLM 实现位于 `src/filterguard/backbones/`：

- `vllm_model.py`：Qwen3 pooling 插件，捕获选定 decoder 层在最终 RMSNorm 前的状态，并提供最终归一化层的表征。
- `vllm_qwen.py`：进程内 vLLM 加载、分词、截断和按批提取；无需生成回复。
- `VllmQwenBackbone.encode()`：返回中间层 `mean,last,q0,q1,q2,q3` 池化特征与最终层表征；可指定 `layers="all"` 提取所有层。
- `iter_token_states()`：按批导出逐 token 状态。训练缓存只保存搜索需要的层及池化特征。

当前 vLLM 实现支持单卡 Qwen3、完整 prefill，关闭 prefix cache 和 chunked prefill，默认 BF16、最大长度 256、批量不超过 30，根据实际资源自行调整。骨干内部使用最后有效 token 的最终层表征供 HyperNet 分类。两个后端可能存在浮点差异，应在实际部署后端核对指标。

## CLI 与 HTTP

```bash
filterguard predict --methods activation_probe --model-id "$MODEL_PATH" --text "Hello, good morning."
filterguard predict --methods policy_hypernet --model-id "$MODEL_PATH" --backend vllm --text "Hello, good morning."
FILTERGUARD_MODEL_ID="$MODEL_PATH" bash interface/server/deployment/run_detection_api.sh
```

服务默认监听 `0.0.0.0:6006`；设置 `FILTERGUARD_BACKEND=vllm` 使用 vLLM。三个 POST 路由为 `/api/explicit_risk_screening`、`/api/neuron_activation_detection`、`/api/policy_conditioned_detection`。Python HTTP 客户端位于 `interface/http_client.py`，只依赖标准库。

[CLI 用法](interface/cli/README.md) · [HTTP 约定](interface/server/README.md)

## 训练与评测

```bash
python scripts/training/train_activation_probe.py --train-path "$TRAIN_PATH" --model-id "$MODEL_PATH" --output-dir outputs/activation_train
python scripts/training/cache_output_representations.py --dataset-path "$TRAIN_PATH" --expected-n 16469 --model-id "$MODEL_PATH" --output-path outputs/hypernet_cache.pt
python scripts/training/train_output_representation_heads.py --train-cache outputs/hypernet_cache.pt --output-dir outputs/hypernet_train
python scripts/evaluation/filterguard/evaluate.py --test-path "$TEST_PATH" --model-id "$MODEL_PATH" --output-dir outputs/evaluation
```

特征提取及评测入口支持 `--backend vllm`。训练结果写入指定目录，需显式传入新头路径或复制到 `Models/` 后部署。层、训练参数和阈值由训练集内部 dev 选择；测试集只做冻结模型评测。训练及评测结果不保存样本文本。

## 目录

```text
src/filterguard/       关键词、Activation Probe、HyperNet 与骨干实现
interface/            Python API、HTTP 客户端、CLI、服务及启动脚本
scripts/training/     训练与表征提取
scripts/evaluation/   三个正式接口的评测
Models/               已训练分类头
```

模块依赖见 [ARCHITECTURE.md](ARCHITECTURE.md)。
