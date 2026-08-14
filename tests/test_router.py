"""针对路由器（should_continue）的测试，覆盖边界情况。"""

from __future__ import annotations

from generator_discriminator.graph import should_continue
from generator_discriminator.state import GraphState


def test_exact_threshold_stops():
    """分数 **正好等于** 阈值时应当停止（>=，而非 >）。"""
    state = GraphState(task="t", score=85, threshold=85, iteration=1, max_iterations=5)
    assert should_continue(state) == "end"


def test_last_iteration_low_score_stops():
    """倒数第二轮（iteration == max-1）的低分应当继续；只有触顶才停。"""
    state = GraphState(task="t", score=10, threshold=85, iteration=4, max_iterations=5)
    assert should_continue(state) == "generator"


def test_iteration_over_max_stops_even_if_score_low():
    """超限一个迭代（防御性）也必须停止。"""
    state = GraphState(task="t", score=10, threshold=85, iteration=6, max_iterations=5)
    assert should_continue(state) == "end"
