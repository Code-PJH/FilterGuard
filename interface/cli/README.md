# CLI

安装后使用 `filterguard`。方法名称为 `keyword`、`activation_probe`、`policy_hypernet`。

```bash
filterguard predict --text "Hello, good morning."
filterguard predict --methods activation_probe --model-id "$MODEL_PATH" --text "Hello, good morning."
filterguard predict --methods policy_hypernet --model-id "$MODEL_PATH" --backend vllm --text "Hello, good morning."
filterguard serve --methods keyword,activation_probe,policy_hypernet --model-id "$MODEL_PATH" --host 0.0.0.0 --port 6006
```

`--text` 可重复使用，总数不超过 30。可使用 `--input-jsonl` 或 stdin 输入；`--task-id` 设置调用标识，`--jsonl` 逐条输出结果。`--policy` 为输出侧指定 policy，可重复使用。模型头可通过 `--artifact-root` 和 `--output-artifact` 覆盖，默认位于 `Models/`。
