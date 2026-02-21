# MoLink v0 `serving_layers` 参数分析

本文分析 `molink/`（v0）中的 `serving_layers`：它的功能、参数生效路径和生效原理。

## 1) 参数功能

`serving_layers` 用来指定当前节点负责推理的 Transformer 层区间，格式为：

- CLI 输入：`--serving-layers "start,end"`
- 语义：闭区间 `[start, end]`

若不传该参数，则默认本节点负责全模型层：`[0, num_hidden_layers - 1]`。

此外，系统会根据该区间自动判断节点是否是“全局首段/末段”：

- `_is_first_rank = (start == 0)`
- `_is_last_rank = (end == num_hidden_layers - 1)`

这两个布尔值会影响首段/末段专属逻辑（如输入嵌入、输出采样、跨节点中间张量传递）。

## 2) 生效路径（从命令行到执行）

### 2.1 CLI 注入

`MolinkEngineArgs.add_cli_args()` 注册 `--serving-layers` 参数，`from_cli_args()` 把解析结果写回 `engine_args.serving_layers`。

### 2.2 Engine 初始化与归一化

`MolinkEngine.__init__()` 中读取 `serving_layers`：

- 空值 -> 默认全层 `[0, num_all_layers - 1]`
- 非空字符串 -> 解析成整数 `[start, end]`

然后计算 `_is_first_rank/_is_last_rank`，并构造 `PipelineConfig(..., serving_layers=...)` 注入 `vllm_config`。

同时，它覆写了 `vllm.distributed.utils.get_pp_indices`，使 PP 分层边界固定返回 `(start, end + 1)`（右边界开区间）。

### 2.3 Executor/Worker 与分布式组初始化

`MolinkMultiprocessingDistributedExecutor` 从 `pipeline_config` 取出：

- `_is_first_rank/_is_last_rank` 传入 worker 的 `init_device`
- `start_layer/end_layer` 用于节点注册（DHT 或 gRPC JoinPipeline）

worker 侧 `init_worker_distributed_environment()` 会把 `_is_first_rank/_is_last_rank` 注入到自定义 PP group（`MolinkGroupCoordinator`）。

### 2.4 模型层真正裁剪

模型构建时，`molink/model_executor/models/utils.py::make_layers()` 使用 `pipeline_config.serving_layers`：

- `[0, start)` 和 `[end+1, num_hidden_layers)` 位置填 `PPMissingLayer`
- 仅在 `[start, end]` 实例化真实 layer

因此 `serving_layers` 直接决定了本节点实际加载/执行哪些层。

### 2.5 运行时转发链路

节点入网时会携带 `start_layer/end_layer`，pipeline 管理逻辑按 `start_layer` 排序得到 `server_list`。

推理执行时：

- 非末段节点继续向下游 push `IntermediateTensors`
- 末段节点产出最终采样结果并回传

这与 `_is_last_rank` 判定一致。

## 3) 生效原理（机制层）

可以概括为“三层联动”：

1. **结构层（Model 构建）**：`serving_layers` -> `make_layers()` -> 仅保留本段真实层。
2. **并行语义层（PP rank 身份）**：由区间边界推导 `_is_first_rank/_is_last_rank`，决定是否接收上游中间态、是否输出最终结果。
3. **网络拓扑层（跨节点编排）**：节点注册携带 `start/end`，路由按 `start_layer` 排序，形成层序一致的数据流。

## 4) 关键结论

- `serving_layers` 在 v0 不是“软提示”，而是**硬生效参数**：会影响模型层实例化、PP 角色身份、以及跨节点路由。
- 区间使用闭区间输入，但在内部与 vLLM PP 兼容时统一转换为右开边界 `(start, end + 1)`。
- 若参数缺省，行为退化为“单节点全层服务”。
