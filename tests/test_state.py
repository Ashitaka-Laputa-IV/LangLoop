"""针对状态模型的校验测试。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from generator_discriminator.state import Evaluation, GraphState


def test_graph_state_defaults():
    """未提供的字段应当回退到声明的默认值（特别注意 iteration=0）。"""
    state = GraphState(task="write a poem")
    assert state.draft == ""
    assert state.score == 0
    assert state.feedback == ""
    assert state.iteration == 0
    assert state.max_iterations == 5
    assert state.threshold == 85
    assert state.history == []


def test_evaluation_requires_valid_range():
    """分数被约束在 0-100；越界应当引发校验错误。"""
    Evaluation(score=50, feedback="ok")  # 合法
    with pytest.raises(ValidationError):
        Evaluation(score=150, feedback="too high")
    with pytest.raises(ValidationError):
        Evaluation(score=-5, feedback="too low")


def test_evaluation_requires_both_fields():
    """score 与 feedback 都是必填项。"""
    with pytest.raises(ValidationError):
        Evaluation(score=50)
    with pytest.raises(ValidationError):
        Evaluation(feedback="no score")
