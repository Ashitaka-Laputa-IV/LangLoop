"""类型化的图状态 + 判别器的结构化输出 schema。

心智模型关键点（共 8 点中的第 1 点）：
在 LangGraph 中，节点之间 **不** 通过函数参数互相传递数据。整张图运行期间
只存在 **一个** 共享状态对象。每个节点读取它，并返回一个「补丁」（一个 dict），
其中包含它想要更新的字段；LangGraph 再把这个补丁合并进状态。
类比 Redux：State 是 store（仓库），每个节点是一个 reducer（规约器）。

为什么用 Pydantic 而不是 TypedDict：
- 运行时校验（保证 score 在 0-100 之间，而不只是任意 int）。
- 声明式默认值（iteration 没人赋值也能从 0 开始）。
- 判别器做结构化输出时，我们复用的是 **同一个** 模型。
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Evaluation(BaseModel):
    """判别器的结构化（STRUCTURED）输出。

    这个模型是我们交给 `llm.with_structured_output(Evaluation)` 的契约。
    提供方（Claude）被 **强制** 返回正好 `{score, feedback}`，且类型正确。
    不再需要手工解析字符串，并祈祷返回的 JSON 格式正确。

    在 Barto-MCP 里你是手工完成这一步的：判别器返回文本，然后你再解析它。
    在这里，框架 + Pydantic 保证了它的类型化。
    """

    score: int = Field(
        ...,
        ge=0,
        le=100,
        description="草稿质量，0 到 100 分。100 = 完美，满足所有评判标准。",
    )
    feedback: str = Field(
        ...,
        description=(
            "具体、可操作的批评意见：缺少什么，或如何改进才能提高分数。"
            "如果分数已经很高，简要说明它好在哪里。"
        ),
    )


class GraphState(BaseModel):
    """贯穿整张图的共享状态。

    每个字段都是一个「通道」，节点从中读取、向其写入。注意每个字段如何
    与规范中的某条需求一一对应。
    """

    # --- 用户输入 ---
    task: str = Field(..., description="提示词。例如「写一段关于 X 的文字」。")

    # --- 由生成器产出 ---
    draft: str = Field(default="", description="最新一轮迭代中生成的内容。")

    # --- 由判别器产出（结构化输出）---
    score: int = Field(default=0, description="判别器给出的最新 0-100 分。")
    feedback: str = Field(default="", description="最新反馈。生成器用它来改进内容。")

    # --- 循环控制 ---
    iteration: int = Field(default=0, description="生成器已运行的次数。守卫会使用它。")
    max_iterations: int = Field(default=5, description="迭代次数的硬上限。防止无限循环。")
    threshold: int = Field(default=85, description="停止并认可草稿为「足够好」的最低分数。")

    # --- 可追溯性 ---
    # 我们为每一轮迭代累积一个快照，以便展示循环是如何演进的。
    # 我们在节点里手动管理它（读取 history、追加、返回新列表），
    # 而不是使用 Annotated reducer：更显式，也更容易解释清楚。
    history: list[dict] = Field(
        default_factory=list,
        description="每轮迭代一条记录：{iteration, score, feedback}。",
    )
