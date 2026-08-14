"""图的节点：生成器与判别器。

心智模型关键点（共 8 点中的第 2 点）：
节点 **仅仅** 是一个函数 `(state) -> dict`。它收到完整的 State，完成自己的工作，
并返回一个包含它想要更新的字段的字典。LangGraph 把这个字典合并进 State。
你不需要返回整个 State：你返回的是 **补丁（PATCH）**。
"""

from __future__ import annotations

import logging
import os

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from .state import Evaluation, GraphState

logger = logging.getLogger(__name__)


def _make_llm() -> ChatAnthropic:
    """构建 Claude 聊天模型。

    为什么用函数而不是模块级常量：为了让我们在 main.py 运行完 load_dotenv()
    之后 **再** 读取 GD_MODEL。如果在导入时就实例化它，.env 还没被加载。
    """
    model = os.getenv("GD_MODEL", "claude-sonnet-4-6")
    # 生成器使用中等偏高的温度，有利于各轮迭代之间产生多样性；
    # 这里取一个对两个节点都适用的中间值。
    return ChatAnthropic(model=model, temperature=0.7, max_tokens=1024)


# ---------------------------------------------------------------------------
# 节点 1：生成器（GENERATOR）
# ---------------------------------------------------------------------------
def generator_node(state: GraphState) -> dict:
    """生成（或 **改进**）草稿。

    - 第 1 轮（还没有反馈）：根据任务从零生成。
    - 后续轮次：采纳判别器的反馈，对草稿进行 **改进**。

    这种「采纳反馈再重新生成」正是你在 Barto-MCP 的 Ralph Loop 中看到的
    左半部分。区别在于：这里没有 `while`，循环由图通过条件边来编排
    （见 graph.py）。
    """
    llm = _make_llm()
    next_iteration = state.iteration + 1

    system = SystemMessage(
        content=(
            "你是一位专业的写作者。请产出清晰、准确、结构严谨的内容。"
            "只返回所要求的内容本身，不要任何开场白或额外的元评论。"
        )
    )

    if state.feedback:
        # 上一轮有反馈 -> 进入「改进」模式。
        human = HumanMessage(
            content=(
                f"任务：{state.task}\n\n"
                f"你上一版草稿是：\n{state.draft}\n\n"
                f"一位评审给它打了 {state.score}/100 分，并给出以下反馈：\n{state.feedback}\n\n"
                "请根据反馈改写内容，以提升质量。"
            )
        )
        mode = "improve"
    else:
        # 第一轮 -> 从零生成。
        human = HumanMessage(content=f"任务：{state.task}\n\n请撰写所要求的内容。")
        mode = "generate"

    response = llm.invoke([system, human])
    draft = response.content if isinstance(response.content, str) else str(response.content)

    # 记录这次状态转移（规范要求）：哪个节点运行了 + 在第几轮。
    logger.info("[generator] mode=%s iteration=%d -> draft of %d chars", mode, next_iteration, len(draft))

    # 返回补丁。这里不碰 score/feedback：那是判别器的工作。
    return {
        "draft": draft,
        "iteration": next_iteration,
    }


# ---------------------------------------------------------------------------
# 节点 2：判别器（DISCRIMINATOR）
# ---------------------------------------------------------------------------
def discriminator_node(state: GraphState) -> dict:
    """评估草稿，并返回一个 **结构化** 的分数 + 反馈。

    这里的硬性要求是：with_structured_output(Evaluation)。LLM 被强制返回
    一个合法的 Evaluation 对象（0-100 的分数 + 反馈），而不是一段松散的文本。
    在 Barto-MCP 里你是手工解析的；在这里由框架来保证。
    """
    llm = _make_llm()
    # .with_structured_output() 包裹了模型：它不再返回文本，而是返回一个
    # Evaluation 的实例（底层使用了 Anthropic 的工具调用能力）。
    evaluator = llm.with_structured_output(Evaluation)

    system = SystemMessage(
        content=(
            "你是一位要求严格但公正的质检评审。请根据清晰度、准确性、结构，"
            "以及是否很好地完成了所要求的任务，给内容打 0 到 100 分。"
            "反馈要具体：指明要改进什么，而不是泛泛而谈。"
        )
    )
    human = HumanMessage(
        content=(
            f"原始任务：{state.task}\n\n"
            f"待评估内容：\n{state.draft}\n\n"
            "请给它打 0 到 100 分，并给出可操作的反馈。"
        )
    )

    evaluation: Evaluation = evaluator.invoke([system, human])

    logger.info(
        "[discriminator] iteration=%d -> score=%d (threshold=%d)",
        state.iteration,
        evaluation.score,
        state.threshold,
    )

    # 把本轮的快照累积进 history（读取 + 追加 + 返回新列表）。
    new_history = state.history + [
        {
            "iteration": state.iteration,
            "score": evaluation.score,
            "feedback": evaluation.feedback,
        }
    ]

    return {
        "score": evaluation.score,
        "feedback": evaluation.feedback,
        "history": new_history,
    }
