# TuFT CPU 本地运行（无 GPU 机器）

本目录用于在**没有 GPU 的机器**上把 TuFT 服务跑起来——适合开发/调试控制面逻辑（session、training run、checkpoint、**重启恢复**等），用客户端打通端到端流程。真实模型行为（LoRA 数学、量化、多卡 FSDP）是 GPU-only，不在本目录覆盖范围内。

```plaintext
examples/cpu_run/
├── run_example.sh          # 一键启动脚本（默认 CPU 模式）
├── tuft_config.example.yaml # 服务配置（按需修改）
└── README.md
```

---

## 1. 原理（为什么无 GPU 也能跑）

服务启动时按环境变量 `TUFT_CPU_TEST` 选择后端：

| 后端 | 正常启动（有 GPU） | `TUFT_CPU_TEST=1`（本目录默认） |
|---|---|---|
| 训练 | HFTrainingBackend / FSDP（CUDA） | `DummyTrainingBackend`（numpy 玩具，loss/梯度为确定性假值） |
| 采样 | VLLMSamplingBackend（Ray/vLLM） | `DummySamplingBackend`（内嵌 mock OpenAI server，固定响应） |

`run_example.sh` 默认帮你设好 `TUFT_CPU_TEST=1`。此时配置里的 `model_path` **永远不会被下载**、模型大小无所谓，placeholder 留着即可。

> 这正是测试套件的默认模式：`tests/conftest.py` 在无 `--gpu` 时自动设置 `TUFT_CPU_TEST=1`，`uv run pytest -m "not integration"` 就是同样的 CPU 环境。

## 2. 前置条件

```bash
# uv（缺的话先装）
curl -LsSf https://astral.sh/uv/install.sh | sh

# 在仓库根目录装依赖（首次需要）
cd /mnt/disk1/weidan.kong/work/TuFT
uv sync
```

## 3. 快速开始

```bash
./examples/cpu_run/run_example.sh
```

默认绑定 `127.0.0.1:10610`。看到日志 `Server initialized successfully` 即就绪。验证：

```bash
curl http://127.0.0.1:10610/api/v1/healthz
# {"status":"ok"}

curl http://127.0.0.1:10610/api/v1/get_server_capabilities
# {"supported_models":[{"model_name":"Qwen/Qwen3-4B",...}, ...]}
```

用 Tinker SDK 连（API key 在配置的 `authorized_users` 里，默认 `tml-local-dev-key`；SDK 要求 key 以 `tml-` 开头）：

```python
import tinker
client = tinker.ServiceClient(base_url="http://localhost:10610", api_key="tml-local-dev-key")
print(client.get_server_capabilities().supported_models[0].model_name)
# Qwen/Qwen3-4B
```

## 4. 常用用法

```bash
# 改端口 / 其他参数透传
./examples/cpu_run/run_example.sh --port 10611
./examples/cpu_run/run_example.sh --log-level debug

# GPU 机器上跑真实后端
GPU=1 ./examples/cpu_run/run_example.sh

# 环境变量覆盖
TUFT_PORT=9999 ./examples/cpu_run/run_example.sh      # 等价于 --port
TUFT_HOST=0.0.0.0 ./examples/cpu_run/run_example.sh   # 局域网可访问
CONFIG=~/my.yaml ./examples/cpu_run/run_example.sh    # 换配置文件
```

| 变量 | 默认 | 说明 |
|---|---|---|
| `GPU` | 0 | 设为 `1` 使用真实后端（HF/FSDP + vLLM，需 GPU） |
| `TUFT_HOST` | `127.0.0.1` | 绑定地址 |
| `TUFT_PORT` | `10610` | 端口 |
| `CONFIG` | 本目录 `tuft_config.example.yaml` | 配置文件路径 |

## 5. 能不能/不能做什么

| 可以 ✅ | 不可以 ❌ |
|---|---|
| 完整 API：session / training run / forward-backward / optim_step | 真实模型前向/采样结果（dummy 返回假数字、固定 token） |
| save / load checkpoint、metadata、`compute_tree_size` | 量化 / 多卡 FSDP / vLLM 行为 |
| **重启恢复**（见下节） | 性能指标（无意义） |
| 客户端端到端联调、写控制面单测 | — |

## 6. 测试重启恢复（issue #140 场景）

一条命令的验证脚本：`verify_seeded_restart.py`（两个阶段）。

**前提**：先把 `examples/cpu_run/tuft_config.example.yaml` 的 `persistence` 从 `DISABLE` 改成 `FILE`：

```yaml
persistence:
  mode: FILE            # 或 REDIS
  file_path: /tmp/tuft_cpu_redis.json   # FILE 模式必填
```

**步骤**（终端 1 保持服务运行）：

```bash
# 1) 启动服务（首次记得 config 里 persistence 已改为 FILE）
./examples/cpu_run/run_example.sh

# 2) 阶段 seed：源 run 训练+存ckpt，再从它 seed 出目标 run
uv run python examples/cpu_run/verify_seeded_restart.py --phase seed
#   → 输出 [PASS] 表示目标 run 已拥有自己的 checkpoint（fix 生效）
#   → 记下它打印的 --run-id

# 3) 模拟崩溃：Ctrl-C 或 kill 服务，然后重新启动（同一份 FILE 存储）
./examples/cpu_run/run_example.sh

# 4) 阶段 check：重启恢复后验证
uv run python examples/cpu_run/verify_seeded_restart.py --phase check --run-id <记下的id>
#   → 输出 [PASS] 表示 run 从自己的checkpoint恢复、权重还在、能继续训练
```

脚本内部断言的正是 fix 的核心行为：cross-run `load_state` 后目标 run 必须 materialize 一个自己的 checkpoint（`_materialize_seeded_checkpoint`），重启后 `restore_from_checkpoint` 从它恢复而不是重插一个全新 adapter。

## 7. 常见问题

- **端口被占**：改 `--port`，或先 `ss -tlnp | grep 10610` 看谁占着。
- **`uv` 未安装**：见第 2 节；脚本也会明确报错。
- **想跑真实模型**：本目录不适用。两条路：GPU 机器（`GPU=1`），或部署到 Modal / Lambda 云 GPU（见仓库 README 的 Deployment 章节）。
- **配置里模型是 4B/8B，会不会要下载**：CPU 模式下不会，配置仅用于注册后端。