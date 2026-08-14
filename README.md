# langgraph-generator-discriminator

[![CI](https://github.com/tincke10/LangLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/tincke10/LangLoop/actions/workflows/ci.yml)

这是一个用 **LangGraph** 重新实现的 **生成器-判别器（Ralph Loop）** 模式：
一种迭代式质量改进循环——生成器产出内容，判别器进行评估，如此反复，
直到达到质量阈值或触达迭代上限。

它对应的是 `Barto-MCP` 仓库里原本**用手写 TypeScript** 实现的同一模式。
本仓库的意义在于展示 **LangGraph 为你“免费提供”了哪些能力**，
而这些能力在手写版本里都得自己进行编排。

---

## 一张图看懂这个思路

```
                    ┌──────────────────┐
        ┌──────────►│     GENERATOR     │
        │           │ (生成 / 改进内容)  │
        │           └────────┬─────────┘
        │                    │  固定边：生成后必然接受评估
        │                    ▼
        │           ┌──────────────────┐
        │           │  DISCRIMINATOR   │
        │           │ (打分 + 反馈)     │
        │           └────────┬─────────┘
        │                    │
        │           should_continue(state)   ← 条件边（路由器）
        │                    │
        │     ┌──────────────┴───────────────┐
        │     │                              │
   分数 < 阈值                     分数 >= 阈值
   且仍有迭代次数                     或 迭代次数 >= 上限
        │     │                              │
        └─────┘                              ▼
   (循环：带着反馈                     [结束 END]
    回到生成器)
```

那条从 `discriminator` **绕回** `generator` 的箭头，就是这个 **循环**。
这正是线性的 LangChain 链 **无法** 建模的部分——也是 LangGraph 存在的理由。

---

## 仓库结构

```
.
├── pyproject.toml                      # 依赖与配置（uv）
├── env.example                         # 环境变量模板（复制为 .env 使用）
├── src/generator_discriminator/
│   ├── state.py                        # GraphState（Pydantic）+ Evaluation（结构化输出）
│   ├── nodes.py                        # generator_node + discriminator_node
│   ├── graph.py                        # StateGraph：节点、边、循环、MemorySaver
│   └── main.py                         # 演示入口
└── README.md
```

每个文件解决什么问题：

| 文件        | 解决的问题                                                               |
|-------------|--------------------------------------------------------------------------|
| `state.py`  | 共享的 **State**（存储）+ 结构化输出的类型化 schema。                     |
| `nodes.py`  | 具体 **工作**：每个节点都是一个函数 `(state) -> dict`（即对状态的一个补丁）。 |
| `graph.py`  | 控制 **流程**：注册节点、连接边、定义 **循环** 与检查点（checkpointing）。  |
| `main.py`   | 加载 `.env`，编译图，并用 `invoke` 运行它。                               |

---

## 如何运行

```bash
# 1. 安装依赖（uv 会自动解析并准备 Python 3.12）
uv sync --python 3.12

# 2. 配置 API 密钥
cp env.example .env        # 并填入 ANTHROPIC_API_KEY

# 3. 运行循环
uv run gd-loop
# 或者：  uv run python -m generator_discriminator.main
```

在日志里你会看到 **每一次状态转移**：哪个节点运行了、在第几次迭代、
得分多少、路由器的决策（继续还是停止）。

---

## 核心概念

### 1. StateGraph
核心结构。它是一个有向图，你在其中声明 **节点**（工作）和 **边**（流程）。
你给它一个 **状态 schema**（这里是一个 Pydantic 模型），它就知道在每一步
如何填充/校验该状态。你通过 `.compile()` 把它 **编译** 成一个可运行的
应用，再使用 `.invoke()` / `.stream()` 来运行。

### 2. State（共享状态）
节点之间 **不通过函数参数传递数据**。整张图贯穿着一个 **唯一** 的状态对象。
每个节点 **读取** 它，并返回一个 **补丁**（一个 dict），其中包含要更新的字段；
LangGraph 会将其合并。思维方式类似 **Redux**：State = store（仓库），node = reducer（规约器）。
默认情况下合并是 **覆盖式** 的；要 **累积**（例如一个列表），你需要使用
*reducer*（`Annotated[list, add]`），或者像我们这里对 `history` 做的那样手动读取并追加。

### 3. Nodes（节点）
一个函数 `(state) -> dict`，仅此而已。它是 **工作单元**。它只返回自己
改动的字段，而不是整个 State。

### 4. Edges（边）
**控制流**，以声明式的方式与业务逻辑分离：
- **固定边**（`add_edge`）："A 之后永远执行 B"。
- **条件边**（`add_conditional_edges`）：运行一个函数 `(state) -> label`，
  并根据结果跳转。**正是它创造了循环。**

### 5. 循环 vs 线性链
LangChain 的链是一个 **DAG（有向无环图）**：`A → B → C`，无法回头。
LangGraph 允许 **循环**：条件边可以把你送回之前的某个节点。
因此它能建模精炼循环、ReAct 智能体、人在回路（human-in-the-loop）等场景。

### 6. 迭代守卫
`max_iterations` 这个停止条件写在条件边的函数（`should_continue`）里。
没有它，一个永远无法超过阈值的草稿会导致 **无限循环**。
这个守卫在任何一个带循环的图中都是 **强制必需** 的。

### 7. 检查点（Checkpointing）
`MemorySaver` 把 **每个节点执行后的状态快照** 按 `thread_id` 索引保存下来。
它支撑了持久化、恢复运行、查看历史、时间旅行（time-travel）以及
人在回路等能力。在生产环境中你会使用 `SqliteSaver` / `PostgresSaver`。

### 8. 结构化输出
`llm.with_structured_output(Evaluation)` 强制模型返回一个合法的 Pydantic 对象
（这里是 `{score, feedback}`），底层使用提供方的工具调用能力。
不再需要手工去解析字符串。

---

## Barto-MCP（手写）对比 LangGraph（本仓库）

| 在 Barto-MCP 里你这样做（手写）                          | 在 LangGraph 里这样建模                                       |
|----------------------------------------------------------|--------------------------------------------------------------|
| 一个在多个函数间传来传去并被修改的对象                   | **State**（Pydantic），由框架负责合并                        |
| `generator()` 和 `discriminator()` 作为松散的函数        | 用 `add_node` 注册的 **节点**                                |
| `while (...) { ... if (cond) break; }`                   | 条件边 `add_conditional_edges` + `should_continue`           |
| while 循环里那句 `if (score >= th || iter >= max) break;` | **路由器函数**，声明式且与逻辑分离                           |
| 手工解析判别器返回的文本                                 | `with_structured_output(Evaluation)`，类型化且有保证          |
| 零散的 `console.log`                                     | 每个节点和路由器里针对每次转移的日志                          |



**1. 这个问题为什么用 LangGraph 而不是 LangChain 的链？**
因为链是一个 **无环** 图（DAG）：它只能从 A 到 B 到 C，无法回头。
而这个问题需要一个 **循环**——生成、评估，如果没达到阈值，就 **返回去**
带着反馈再次生成。LangGraph 支持闭合该循环的条件边；链不行。
你在 `graph.py` 里能看到：条件边把 `"generator" -> "generator"` 映射起来，
那条回指的箭头就是循环本身。

**2. 节点之间不传参数，它们怎么通信？**
通过 **共享的 State**。每个节点收到完整的 State，完成自己的工作，
并返回一个 **补丁 dict**，其中包含它要更新的字段；LangGraph 把它合并进 State。
这就是 Redux 模型：State 是仓库，每个节点是一个 reducer。
`generator` 写入 `draft`；`discriminator` 从 State 中读取那个 `draft`，
再写入 `score` / `feedback`。

**3. 怎么避免无限循环？**
通过条件边函数里的 **守卫**（`should_continue`）。它有两个停止条件：
`score >= threshold`（已达到质量）**或** `iteration >= max_iterations`（尝试次数用尽）。
`generator` 每跑一轮就把 `iteration` 加一，所以第二个停止条件最终总会被触发。
没有这个守卫，一个永远无法超过阈值的草稿会永远跑下去。

**4. 图本身就能跑，还要检查点器（`MemorySaver`）干嘛？**
它把 **每个节点执行后的状态快照** 按 `thread_id` 索引保存下来。
这带来：恢复被中断的运行、逐步查看历史、*时间旅行*（回到之前的某个状态）
以及 *人在回路*（暂停、让人类修改 State，再继续）。
`MemorySaver` 是内存版，用于演示和测试；生产环境中你会使用
`SqliteSaver` 或 `PostgresSaver`。这也解释了为什么只要图带检查点器，
`invoke` 就必须在 `config` 中传入 `thread_id`。

**5. 怎么保证判别器返回的是数字分数而不是自由文本？**
使用 `llm.with_structured_output(Evaluation)`，其中 `Evaluation` 是一个
带有 `score: int (0-100)` 和 `feedback: str` 的 Pydantic 模型。
其底层利用提供方的 **工具调用** 能力，强制模型产出符合该 schema 的对象；
Pydantic 负责校验类型和取值范围。如果模型试图返回非法内容，校验会失败，
而不是让错误数据继续传播。这正是手工解析字符串的脆弱之处所在。
