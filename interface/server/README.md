# HTTP 服务

```bash
FILTERGUARD_MODEL_ID=/path/to/Qwen3-4B-Instruct-2507 bash interface/server/deployment/run_detection_api.sh
```

默认监听 `0.0.0.0:6006`。三个检测接口共用同一进程，服务器只在启动时加载模型。

| 路由 | 输入 |
| --- | --- |
| `GET /health` | 无 |
| `POST /api/explicit_risk_screening` | `task_id, texts` |
| `POST /api/neuron_activation_detection` | `task_id, texts` |
| `POST /api/policy_conditioned_detection` | `task_id, texts, policies`（可选） |

```bash
curl -X POST http://127.0.0.1:6006/api/neuron_activation_detection \
  -H 'Content-Type: application/json' \
  -d '{"task_id":"example","texts":["Hello, good morning."]}'
```

兼容路由 `/predict`、`/predict/{method}` 与 `/v1/moderate` 仍可使用，正式集成推荐上述三个 API 路由。`interface/http_client.py` 提供相应 Python 函数封装。

[部署参数](deployment/README.md)
