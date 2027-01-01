import json
import sys
import time
from collections.abc import Sequence
from typing import get_args

import click
from vllm.renderers.params import ChatParams

from tests.conftest import require_compute_node
from tests.vllm_prompt import prompt_tokens
from tiny_harness.llms.vllm import VLLM, Goedel8B, Qwen9B
from tiny_harness.tools.tool import discover_tools


class ModelValidation:
    @staticmethod
    def _tokenizing(model: VLLM) -> None:
        tools = [tool.spec for tool in discover_tools()]
        messages = [{"role": "system", "content": "You are a coding assistant."}, {"role": "user", "content": "Print 1234567890."}, {"role": "assistant", "content": "<tool_call>\n<function=bash>\n<parameter=command>\necho 1234567890\n</parameter>\n</function>\n</tool_call>", "reasoning": "Echo the digits 1234567890."}, {"role": "tool", "content": "exit code 0\n1234567890\n"}]
        params = ChatParams(chat_template_kwargs={"enable_thinking": False, "add_generation_prompt": True, "tools": tools, "tokenize": False})
        _, (rendered,) = model.engine.renderer.render_chat([messages], params, model.engine.renderer.default_chat_tok_params.with_kwargs(add_special_tokens=False))
        assert prompt_tokens(model, messages, tools) == rendered["prompt_token_ids"]
        print(f"PASS tokenize: {len(rendered['prompt_token_ids'])} prompt tokens")

    @staticmethod
    def _response_grammar(model: VLLM) -> None:
        start = time.time()
        schema = {"type": "object", "properties": {"status": {"type": "string", "enum": ["ok", "fail"]}}, "required": ["status"], "additionalProperties": False}
        reply, error = model([{"role": "user", "content": 'Return JSON with status set to "ok".'}], [], response_grammar=schema)
        assert error is None and not reply.calls, f"response grammar failed: {error or reply.calls}"
        assert json.loads(reply.content) == {"status": "ok"}, reply.content
        print(f"PASS response grammar: {time.time() - start:.0f}s")

    @staticmethod
    def _model_switch(backend: VLLM.Backend) -> None:
        start = time.time()
        with Goedel8B(backend=backend, max_tokens=1) as peer:
            ((_, _, tokens),) = peer(requests=[("Reply with OK.", 41)])
            assert tokens == 1
        with Qwen9B(backend=backend, enable_thinking=False) as model:
            reply, error = model([{"role": "user", "content": "Reply with OK."}], [])
            assert error is None and reply.content
        print(f"PASS model_switch: {time.time() - start:.0f}s")

    def __new__(cls, *, backend: VLLM.Backend = "cpu") -> None:
        require_compute_node()
        with Qwen9B(backend=backend, enable_thinking=False, max_model_len=16384, max_tokens=4096) as model:
            ModelValidation._tokenizing(model)
            ModelValidation._response_grammar(model)
        ModelValidation._model_switch(backend)


@click.command(name="e2e")
@click.option("--backend", type=click.Choice(tuple(sorted(get_args(VLLM.Backend)))), default="cpu")
def _cli(backend: VLLM.Backend) -> None:
    ModelValidation(backend=backend)


def main(argv: Sequence[str] | None = None) -> None:
    try:
        _cli.main(args=None if argv is None else list(argv), prog_name=_cli.name, standalone_mode=False)
    except click.ClickException as err:
        err.show()
        sys.exit(err.exit_code)


if __name__ == "__main__":
    main()
