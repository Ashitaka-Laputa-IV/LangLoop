"""StateGraph 构建：节点 + 边 + 循环 + 检查点。

心智模型关键点（共 8 点中的第 3、4 点）：
- 边 = 控制流。有固定的（add_edge），也有条件的（add_conditional_edges）。
- 条件边正是创造 **循环** 的东西：它从判别器绕回生成器。
  这是线性的 LangChain 链 **做不到** 的。这也是 LangGraph 存在的全部理由。
"""

from __future__ import annotations

import logging

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph

from .nodes import discriminator_node, generator_node
from .state import GraphState

logger = logging.getLogger(__name__)


def should_continue(state: GraphState) -> str:
    """条件边的 **决策** 函数。即整个循环的大脑。

    它查看 State 并返回一个标签（"end" 或 "generator"）。LangGraph 用这个
    标签来判断该跳转到哪个节点。它以声明式的方式，替代了在 Barto-MCP 里
    埋在某个 `while` 之中的那句
    `if (score >= threshold || iteration >= max) break;`。

    两个停止条件（第二个是规范里的防无限循环守卫）：
      1. score >= threshold  -> 草稿已经足够好。
      2. iteration >= max_iterations -> 尝试次数用尽；无论如何都停止。
    """
    if state.score >= state.threshold:
        logger.info("[router] score %d >= threshold %d -> END", state.score, state.threshold)
        return "end"

    if state.iteration >= state.max_iterations:
        logger.info(
            "[router] iteration %d >= max %d -> END (anti infinite-loop guard)",
            state.iteration,
            state.max_iterations,
        )
        return "end"

    logger.info("[router] score %d < threshold -> back to GENERATOR with the feedback", state.score)
    return "generator"


def build_graph():
    """构建并编译图。返回一个可运行的应用（.invoke / .stream）。"""

    # 1) 创建图，并声明它使用哪个状态 schema。这让 LangGraph 知道
    #    在每一步如何填充/校验 State（它会把它强制转换为 GraphState）。
    workflow = StateGraph(GraphState)

    # 2) 注册节点。逻辑名 -> 函数。（规范中的 add_node）
    workflow.add_node("generator", generator_node)
    workflow.add_node("discriminator", discriminator_node)

    # 3) 入口点：图从哪里开始。（规范中的 set_entry_point）
    workflow.set_entry_point("generator")

    # 4) 固定边：生成器之后我们 **总是** 去判别器。
    #    这里没有需要做的决策：你生成了 -> 你就接受评估。
    workflow.add_edge("generator", "discriminator")

    # 5) 条件边：循环所在。（规范中的 add_conditional_edges）
    #    判别器之后我们运行 should_continue(state)。根据它的返回值：
    #      "generator" -> 再生成一次（闭合循环）
    #      "end"       -> 我们完成了
    #    第三个参数是「映射」：标签 -> 实际的目标节点。
    workflow.add_conditional_edges(
        "discriminator",
        should_continue,
        {
            "generator": "generator",  # <- 这条回指的箭头就是循环
            "end": END,                # END 是 LangGraph 特殊的终止节点
        },
    )

    # 6) 检查点（规范要求）：MemorySaver 把 **每个节点执行后** 的状态快照
    #    保存在内存中，并按 thread_id 索引。它为你带来：
    #      - 各步骤之间的状态持久化
    #      - 恢复 / 查看运行历史的能力
    #      - 人在回路与时间旅行的基石
    #    （生产环境你会使用 SqliteSaver/PostgresSaver；MemorySaver 用于演示和测试。）
    checkpointer = MemorySaver()

    # 7) compile() 冻结拓扑结构，并交给我们这个可运行的应用。
    return workflow.compile(checkpointer=checkpointer)
