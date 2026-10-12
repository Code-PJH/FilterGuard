# FilterGuard 架构

Python API、CLI 与 HTTP 共同调用核心检测实现。分类头位于 `Models/`，骨干由运行方提供。

```text
interface/api/ ─── input_side/keyword.py
               ├── middle/inference/activation_probe.py
               └── output_side/inference.py
interface/cli/ 与 interface/server/ ─── interface/api/
scripts/training/ 与 scripts/evaluation/ ─── src/filterguard/
```

## 输入侧

`input_side/keyword.py` 按规则匹配文本，将命中规则的权重累计为风险分数，与阈值比较。默认规则位于 `input_side/resources/keyword_rules_base.json`，可独立调用。

## 中间侧

Activation Probe 从冻结 Qwen 骨干的指定层提取 token 池化特征，各特征块经 L2 归一化后拼接。L1 线性头先预测风险类别，再用该类别的二分类头判断异常。每个二分类头用所属类别的异常样本与全部正常样本训练。

`middle/inference/activation_probe.py` 负责加载两个冻结 artifact 并执行推理；`middle/training/` 提供特征提取、线性头训练、dev 搜索与阈值选择。推理不读取真实 L1，缺失 L1 的训练样本不参与 L1 头训练，正常样本仍可参与二分类头训练。

## 输出侧

Policy HyperNet 使用文本与 policy 的最终层表征，经 L2 归一化后，policy 表征通过超网络生成适配参数和分类权重。对各 policy 计算风险分数，取最大值进行二分类，并返回命中的原始 policy。

正式模型使用 policy 监督损失与权重 0.3 的聚合二分类损失，按训练集来源和二分类标签分组平衡采样。默认 policy 为四个 L1 类别；调用方可以传入自己的 policy 文本。

`output_side/representations.py` 负责表征提取，`representation_heads.py` 定义 HyperNet，`head_training.py` 负责训练及 dev 阈值校准，`inference.py` 加载冻结头。

## 骨干后端

`backbones/shared_transformers.py` 管理进程内 Transformers 模型池及锁。同模型路径、精度、设备与注意力配置下两个神经接口可共享骨干，tokenizer 和分类头保持独立。

`backbones/vllm_model.py` 是 Qwen3 pooling 插件，`vllm_qwen.py` 封装单卡 vLLM 提取器。它捕获指定中间层与最终层状态，支持池化与逐 token 提取。联合初始化时先建立 Activation 骨干，再由 HyperNet 复用。各接口仍单独执行文本前向；共享权重不代表一次调用自动联合计算两个接口。

## 交互与结果

`interface/api/` 定义请求、统一结果封装及进程内初始化；`interface/http_client.py` 封装相同检测函数的 HTTP 调用。CLI 与 HTTP 服务调用同一检测实现，输入使用 `task_id`、`texts` 及可选 `policies`。标准结果不回显输入文本。
