"""针对节点的单元测试：生成器与判别器。"""

from __future__ import annotations

from generator_discriminator.nodes import discriminator_node, generator_node
from generator_discriminator.state import Evaluation, GraphState


def test_generator_first_round_has_no_feedback(patch_llm):
    """第一轮没有任何反馈：应当从零生成，且不引用先前的草稿。"""
    from fakes import FakeLLM

    fake = patch_llm(FakeLLM(draft="fresh draft"))
    state = GraphState(task="write a poem", iteration=0)

    patch = generator_node(state)

    # 返回的是补丁：更新了 draft 并自增了 iteration。
    assert patch["draft"] == "fresh draft"
    assert patch["iteration"] == 1
    # 因为是首轮，提示词不应包含 "Your previous draft"。
    all_text = " ".join(str(m.content) for m in fake.invoke_messages[0])
    assert "Your previous draft" not in all_text


def test_generator_improve_round_uses_feedback(patch_llm):
    """后续轮次把反馈回填进提示词，以驱动改进。"""
    from fakes import FakeLLM

    fake = patch_llm(FakeLLM(draft="better draft"))
    state = GraphState(
        task="write a poem",
        draft="old draft",
        score=40,
        feedback="make it rhyme",
        iteration=1,
    )

    patch = generator_node(state)

    assert patch["draft"] == "better draft"
    assert patch["iteration"] == 2
    # 改进模式应当把上一轮的反馈纳入提示词。
    all_text = " ".join(str(m.content) for m in fake.invoke_messages[0])
    assert "make it rhyme" in all_text
    assert "old draft" in all_text


def test_discriminator_returns_structured_evaluation(patch_llm):
    """判别器应当返回一个类型化的 Evaluation（而非一段字符串）。"""
    from fakes import FakeLLM

    fake = patch_llm(
        FakeLLM(draft="x", evaluations=[Evaluation(score=77, feedback="close")])
    )
    state = GraphState(task="t", draft="some content", iteration=1)

    patch = discriminator_node(state)

    assert patch["score"] == 77
    assert patch["feedback"] == "close"
    # 判别器会把本轮快照累积进 history。
    assert patch["history"] == [
        {"iteration": 1, "score": 77, "feedback": "close"}
    ]
