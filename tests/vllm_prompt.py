from typing import Any
from unittest.mock import patch

import pytest

from tiny_harness.llms.vllm import VLLM


def prompt_tokens(model: VLLM, messages: list[dict[str, Any]], tools: list[dict[str, object]]) -> list[int]:
    with patch.object(model.engine, "generate", side_effect=RuntimeError("captured prompt")) as generate:
        with pytest.raises(RuntimeError, match="captured prompt"):
            model(messages, tools)
    generate.assert_called_once()
    return generate.call_args.args[0]["prompt_token_ids"]
