"""LLM 的测试替身。无网络，完全确定性。

这是测试策略的核心：我们 **不** 测试 Anthropic（那不是我们的代码，非确定性，
还花钱）。我们通过 monkeypatch（见 conftest.py）把 ChatAnthropic 换成这些
替身，来测试 **我们自己的图逻辑**。

这个 fake 必须满足节点使用模型的两种方式：
  - generator_node:     llm.invoke([...]).content              -> 一个字符串草稿
  - discriminator_node: llm.with_structured_output(Evaluation)
                            .invoke([...])                      -> 一个 Evaluation 实例
"""

from __future__ import annotations

from generator_discriminator.state import Evaluation


class FakeResponse:
    """模拟 llm.invoke() 返回的消息对象：只需要 `.content`。"""

    def __init__(self, content: str):
        self.content = content


class FakeStructuredLLM:
    """模拟 llm.with_structured_output(Evaluation)。

    返回一个预先填充好的 Evaluation 对象序列，每次调用返回一个。
    序列耗尽后，会一直返回最后一个。这让测试可以用例如 [50, 70, 90]
    这样递增的分数来驱动循环，从而证明循环会收敛。
    """

    def __init__(self, evaluations: list[Evaluation]):
        self._evaluations = list(evaluations)
        self.calls = 0  # 判别器请求评估的次数

    def invoke(self, messages):
        idx = min(self.calls, len(self._evaluations) - 1)
        self.calls += 1
        return self._evaluations[idx]


class FakeLLM:
    """测试中 ChatAnthropic 的即插即用替代品。

    同一个实例会在整次图运行中被复用（见 patch_llm fixture），
    所以它的内部调用计数器能跨迭代存活——这正是让端到端循环测试
    保持确定性的原因。
    """

    def __init__(self, draft: str = "a draft", evaluations: list[Evaluation] | None = None):
        self.draft = draft
        self.evaluations = evaluations or [Evaluation(score=100, feedback="perfect")]
        # 记录生成器发出的每一组消息，以便测试对提示词（例如 "improve" 模式
        # 是否包含了反馈）进行断言。
        self.invoke_messages: list = []
        self._structured = FakeStructuredLLM(self.evaluations)

    # 生成器节点使用。
    def invoke(self, messages):
        self.invoke_messages.append(messages)
        return FakeResponse(self.draft)

    # 判别器节点使用。
    def with_structured_output(self, schema):
        assert schema is Evaluation, "判别器必须请求 Evaluation schema"
        return self._structured
