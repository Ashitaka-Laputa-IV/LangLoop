"""演示入口。加载 .env，构建图，并运行循环。

运行方式：  uv run gd-loop
      或：  uv run python -m generator_discriminator.main
"""

from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv

from .graph import build_graph


def _configure_logging() -> None:
    """基础日志配置，记录每一次状态转移（规范要求）。"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
    )


def main() -> None:
    # 1) 在触碰 LLM 之前，从 .env 加载 ANTHROPIC_API_KEY（以及 GD_MODEL，如果存在）。
    load_dotenv()
    _configure_logging()

    if not os.getenv("ANTHROPIC_API_KEY"):
        print("ERROR: ANTHROPIC_API_KEY is missing. Copy env.example to .env and fill in the key.")
        sys.exit(1)

    # 2) 构建应用（图已带着检查点器编译完成）。
    app = build_graph()

    # 3) thread_id：在检查点器中标识本次运行。使用同一个 thread_id，
    #    你可以恢复/查看已保存的状态。只要编译后的图带有检查点器，
    #    它就是 **必需** 的。
    config = {"configurable": {"thread_id": "demo-1"}}

    # 4) 初始状态。我们只设置用户提供的部分；其余使用 Pydantic 模型的
    #    默认值（draft=""，score=0，iteration=0，……）。
    initial_state = {
        "task": "Write a clear and engaging paragraph explaining what LangGraph is and why it's useful for cyclic LLM workflows.",
        "max_iterations": 5,
        "threshold": 85,
    }

    print("=" * 70)
    print("GENERATOR-DISCRIMINATOR LOOP (Ralph Loop in LangGraph)")
    print("=" * 70)
    print(f"Task: {initial_state['task']}\n")

    # 5) invoke() 运行图直到抵达 END，并返回最终的 State（dict）。
    final_state = app.invoke(initial_state, config=config)

    # 6) 运行报告。
    print("\n" + "=" * 70)
    print("LOOP EVOLUTION")
    print("=" * 70)
    for entry in final_state["history"]:
        print(f"  iteration {entry['iteration']}: score={entry['score']}")
        print(f"      feedback: {entry['feedback']}")

    print("\n" + "=" * 70)
    print(f"FINAL RESULT  (score={final_state['score']}, iterations={final_state['iteration']})")
    print("=" * 70)
    print(final_state["draft"])


if __name__ == "__main__":
    main()
