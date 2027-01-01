from typing import get_args

from tiny_harness.llms.vllm import VLLM


def backend_choices() -> tuple[str, ...]:
    return tuple(sorted(get_args(VLLM.Backend)))
