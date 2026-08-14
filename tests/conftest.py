"""共享的 pytest fixtures。

关键的 fixture 是 `patch_llm`：它把 nodes 模块里真正的 `_make_llm()` 替换成
一个 FakeLLM。因为节点在运行时会按名字调用 `_make_llm()`，所以只需对模块属性
打猴子补丁即可——不需要直接去动 ChatAnthropic。
"""

from __future__ import annotations

import pytest
from fakes import FakeLLM


@pytest.fixture
def patch_llm(monkeypatch):
    """返回一个助手函数，它安装一个 FakeLLM 并把它交回来供断言使用。

    用法：
        fake = patch_llm(FakeLLM(evaluations=[...]))

    我们把 `_make_llm` 打补丁为每次调用都返回 **同一个** fake，这样它的内部计数器
    就能在一次图运行内的所有生成器/判别器调用之间持续存在。
    """

    def _install(fake: FakeLLM) -> FakeLLM:
        monkeypatch.setattr("generator_discriminator.nodes._make_llm", lambda: fake)
        return fake

    return _install
