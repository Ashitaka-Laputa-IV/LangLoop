"""针对图结构、循环路由与端到端行为的测试。"""

from __future__ import annotations

from generator_discriminator.graph import should_continue
from generator_discriminator.state import Evaluation, GraphState

from conftest import patch_llm  # noqa: F401  （fixture 由 pytest 注入，这里仅用于类型提示）


# ---------------------------------------------------------------------------
# should_continue 路由器
# ---------------------------------------------------------------------------
def test_should_continue_ends_when_score_meets_threshold():
    """分数达到阈值时，循环应当停止（"end"）。"""
    state = GraphState(task="t", score=90, threshold=85, iteration=1, max_iterations=5)
    assert should_continue(state) == "end"


def test_should_continue_ends_when_max_iterations_reached():
    """即便分数仍低，迭代次数触顶也必须停止（防无限循环守卫）。"""
    state = GraphState(task="t", score=10, threshold=85, iteration=5, max_iterations=5)
    assert should_continue(state) == "end"


def test_should_continue_loops_when_below_threshold_and_iters_remain():
    """分数低于阈值且仍有迭代次数时，应当回到生成器（"generator"）。"""
    state = GraphState(task="t", score=40, threshold=85, iteration=1, max_iterations=5)
    assert should_continue(state) == "generator"


# ---------------------------------------------------------------------------
# 端到端：编译后的图在真实循环下收敛
# ---------------------------------------------------------------------------
def test_graph_converges_and_stops(patch_llm):
    """用确定性的 fake 驱动整张图，并断言它既循环又会在达标时停止。"""
    from generator_discriminator.graph import build_graph

    # 分数逐轮递增：第一轮 50，第二轮 70，第三轮 90（>= 阈值 85）-> 停止。
    evaluations = [
        Evaluation(score=50, feedback="ok"),
        Evaluation(score=70, feedback="better"),
        Evaluation(score=90, feedback="great"),
    ]
    fake = patch_llm(
        __import__("fakes").FakeLLM(draft="improved draft", evaluations=evaluations)
    )

    app = build_graph()
    config = {"configurable": {"thread_id": "test-converge"}}
    result = app.invoke(
        {"task": "write something", "max_iterations": 5, "threshold": 85},
        config=config,
    )

    # 判别器被调用了 3 次（50 -> 70 -> 90），然后路由器停止。
    assert fake._structured.calls == 3
    assert result["score"] == 90
    assert result["iteration"] == 3
    # 每一轮都在 history 里留下了一条记录。
    assert len(result["history"]) == 3


def test_graph_stops_at_max_iterations(patch_llm):
    """如果永远达不到阈值，max_iterations 守卫应当终止循环。"""
    from generator_discriminator.graph import build_graph

    # 分数始终停在 30，永远低于阈值 85。
    evaluations = [Evaluation(score=30, feedback="low")] * 10
    fake = patch_llm(
        __import__("fakes").FakeLLM(draft="draft", evaluations=evaluations)
    )

    app = build_graph()
    config = {"configurable": {"thread_id": "test-max"}}
    result = app.invoke(
        {"task": "write something", "max_iterations": 5, "threshold": 85},
        config=config,
    )

    # 守卫在 iteration == max_iterations 时触发，所以判别器被调用了正好 5 次。
    assert fake._structured.calls == 5
    assert result["iteration"] == 5
    assert result["score"] == 30
