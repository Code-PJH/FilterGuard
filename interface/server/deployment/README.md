# 服务启动

`run_detection_api.sh` 启动 Keyword、Activation Probe 和 Policy HyperNet。

| 环境变量 | 默认值 |
| --- | --- |
| `FILTERGUARD_MODEL_ID` | 必填，本地骨干目录 |
| `FILTERGUARD_PYTHON` | `python3` |
| `FILTERGUARD_BACKEND` | `transformers`，可选 `vllm` |
| `FILTERGUARD_HOST` | `0.0.0.0` |
| `FILTERGUARD_PORT` | `6006` |
| `FILTERGUARD_DEVICE` | `auto` |
| `FILTERGUARD_DTYPE` | `artifact` |
| `FILTERGUARD_BATCH_SIZE` | `30` |

```bash
FILTERGUARD_MODEL_ID="$MODEL_PATH" FILTERGUARD_PYTHON=python \
  bash interface/server/deployment/run_detection_api.sh
```

需要脱离终端持续运行时：

```bash
nohup env FILTERGUARD_MODEL_ID="$MODEL_PATH" FILTERGUARD_PYTHON=python \
  bash interface/server/deployment/run_detection_api.sh > service.log 2>&1 &
```

`nohup` 只用于脱离终端；崩溃重启可由集成方的 systemd、Supervisor 或容器重启策略管理。
