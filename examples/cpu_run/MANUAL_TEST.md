# 手动验证 commit：issue #140（seeded run 必须拥有自己的 checkpoint）

> 适用 commit：`b7fcdbf fix: issue 140 - save missing ckpt`
> 环境：无 GPU 机器，CPU 模式（`TUFT_CPU_TEST=1`，dummy 后端）
> 全程手动敲，不依赖验证脚本；每步都说明"看到什么才对"。

核心逻辑：当 A run 用 `load_state` 从 B run 的 checkpoint 加载权重（seed 出新 run）时，
A 必须**登记一个属于自己名字下的 checkpoint**（`_materialize_seeded_checkpoint`），否则重启后
恢复逻辑会认为 A"没有 checkpoint"，重插一个全新 adapter——你加载的权重就丢了，futures 也会
被以 "No checkpoint found" 失败。

---

## Step 0 准备：开启持久化（必须）

编辑 `examples/cpu_run/tuft_config.example.yaml`（第 ~113 行）：

```diff
 persistence:
-  mode: DISABLE  # Options: DISABLE, REDIS, FILE
+  mode: FILE
+  file_path: /tmp/tuft_cpu_redis.json
```

> `persistence` 段下方已有 `# For FILE mode:` 的注释示例，可参考。
> 用 `FILE` 即可，不需要装 Redis。

重启服务（若 `10610` 已在跑，先杀掉；重启后才带着新配置和 `tml-local-dev-key`）：

```bash
./examples/cpu_run/run_example.sh
```

看到日志 `Server initialized successfully` 即就绪。

---

## Step 1 建源 run，训练两步

新开一个终端，逐行复制进 python：

先进入仓库的 `.venv`（否则 `import tinker` 会报 ModuleNotFoundError）：

```bash
cd /mnt/disk1/weidan.kong/work/TuFT
source .venv/bin/activate
python -c "import tinker; print(tinker.__version__)"   # 验证：应打印 0.24.x
```

> 或者不用激活，每次/首行用 `uv run python` 代替 `python`。

```python
import tinker
from tinker import types

client = tinker.ServiceClient(base_url="http://localhost:10610", api_key="tml-local-dev-key")
rest = client.create_rest_client()

source = client.create_lora_training_client(base_model="Qwen/Qwen3-4B", rank=8)
```

看什么：不报错；后续每步 `.result(timeout=60)` 同步等结果，异常会直接抛出。

```python
datum = types.Datum(
    model_input=types.ModelInput.from_ints([3, 4, 5, 6]),
    loss_fn_inputs={
        "target_tokens": types.TensorData(data=[7, 8, 9, 10], dtype="int64", shape=[4]),
        "weights": types.TensorData(data=[1.0, 1.0, 1.0, 1.0], dtype="float32", shape=[4]),
    },
)
print(source.forward_backward([datum], "cross_entropy").result(timeout=60).metrics)
print(source.optim_step(types.AdamParams(learning_rate=1e-4)).result(timeout=60).metrics)
```

看什么：类似 `{'loss:sum': 0.17, ...}` 的 dict。dummy 后端数值是假的，只为造出"训练过"的状态。

---

## Step 2 源 run 存 checkpoint

```python
saved = source.save_state("seed-source").result(timeout=60)
print(saved.path)
```

看什么：输出形如

```
tinker://91293722-c518-.../weights/seed-source
```

记下这个路径（下一步要用），这就是"源 run 的成果"。

---

## Step 3 建目标 run，cross-run 加载（关键一步）

```python
dest = client.create_lora_training_client(base_model="Qwen/Qwen3-4B", rank=8)
dest_run_id = dest.get_info().model_id
print("目标 run id:", dest_run_id)

print("加载前目标run的checkpoint数:", len(rest.list_checkpoints(dest_run_id).result(timeout=30).checkpoints))
```

看什么：`加载前目标run的checkpoint数: 0` —— 新 run 名下没有任何 checkpoint。

然后执行被修复的路径——把源的 checkpoint 加载进目标 run：

```python
dest.load_state_with_optimizer(saved.path).result(timeout=60)

ckpts = rest.list_checkpoints(dest_run_id).result(timeout=30)
print("加载后目标run的checkpoint数:", len(ckpts.checkpoints))
for c in ckpts.checkpoints:
    print("   type =", c.checkpoint_type, "  path =", c.tinker_path)
```

看什么 —— **整场测试最重要的一个观测点，应当是**：

```
加载后目标run的checkpoint数: 1
   type = training  path = tinker://<目标run的id>/weights/checkpoint-0001
```

> 📌 `checkpoint-0001` 的 path 里是**目标 run 自己的 id**。
> 修复前这里输出 `0`（只加载进内存、没在目标 run 名下登记自己的 checkpoint），
> 一到重启，加载的权重就丢了。输出 `1` 说明 `_materialize_seeded_checkpoint` 生效。

---

## Step 4 模拟崩溃 + 重启

杀服务（Ctrl-C 或 `kill`），再启动：

```bash
./examples/cpu_run/run_example.sh
```

别怕：FILE 持久化文件就是为这一刻存在，重启会从它恢复 run/checkpoint/futures。

---

## Step 5 验证重启恢复

等服务就绪后，回到 python 终端（连接已断，重新连）：

```python
import tinker
client = tinker.ServiceClient(base_url="http://localhost:10610", api_key="tml-local-dev-key")
rest = client.create_rest_client()

run = rest.get_training_run("在这里填目标run的id").result(timeout=30)
print("重启后 run 还在吗:", run.training_run_id)
print("corrupted:", run.corrupted)          # 应为 False
```

```python
ckpts = rest.list_checkpoints(run.training_run_id).result(timeout=30)
print("重启后目标run的checkpoint数:", len(ckpts.checkpoints))      # 应为 1
resume_path = ckpts.checkpoints[-1].tinker_path
```

看什么：run 找得到、`corrupted: False`、还有 1 个自己的 training checkpoint。

最后从**它自己的 checkpoint** 重新挂载并再训一步，证明权重真的恢复了、不是全新 adapter：

```python
resumed = client.create_training_client_from_state_with_optimizer(resume_path, base_model="Qwen/Qwen3-4B")
print(resumed.forward_backward([datum], "cross_entropy").result(timeout=60).metrics)
```

看什么：正常返回 metrics dict，不抛 "No checkpoint found" / "Adapter not found"。

---

## Step 6（可选）反向对照：去掉修复跑一遍，确认测试有效

把训练控制器临时退回 commit 之前的版本，重做 Step 3，应当看到 `0`：

```bash
git show b7fcdbf^:src/tuft/training_controller.py > src/tuft/training_controller.py
git show b7fcdbf^:src/tuft/state.py > src/tuft/state.py
./examples/cpu_run/run_example.sh      # 重启才会加载旧代码
# ...重做 Step 3 → 加载后 checkpoint 数应为 0...
# 看完还原本地源码（恢复到你 commit 的修复状态）
git restore src/tuft/training_controller.py src/tuft/state.py
```

> 工作区目前是干净的（fix 就是 HEAD 内容），`git restore` 可复原。
> 这条让你确信测法本身是有效的，不是摆设。

---

## 遇阻排查

| 现象 | 原因与处理 |
|---|---|
| `ModuleNotFoundError: No module named 'tinker'` | 没进仓库 venv；先 `source .venv/bin/activate`，或用 `uv run python` 启动 |
| `The api_key must start with the 'tml-' prefix` | SDK 0.24.x 强校验 key 前缀；用 `tml-local-dev-key`（配在 `authorized_users`） |
| Step 5 `get_training_run` 404 / 列表为空 | 重启时没用同一份 store——检查 `file_path` 是否一致（`/tmp/tuft_cpu_redis.json`） |
| `forward_backward` 抛异常 | 确认从 Step 4 之后、用自己 checkpoint 挂载（Step 5），不是旧连接/旧 run |
| 想更快跑通 | `uv run python examples/cpu_run/verify_seeded_restart.py --phase seed` 和 `--phase check --run-id <id>` 即本流程的自动化版 |