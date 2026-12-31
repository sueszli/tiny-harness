import sys
from collections.abc import Sequence
from typing import cast, get_args

import click

from tiny_harness.llms.vllm import VLLM


def _parse(argv: Sequence[str] | None, *, compaction: bool) -> tuple[VLLM.Backend, bool]:
    params: list[click.Parameter] = [click.Option(["--backend"], type=click.Choice(tuple(sorted(get_args(VLLM.Backend)))), default="cpu")]
    if compaction:
        params.append(click.Option(["--compaction"], is_flag=True, default=False))
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = click.Command("e2e", params=params)
    try:
        ctx = cmd.make_context("e2e", args)
    except click.exceptions.Exit as exc:
        sys.exit(exc.exit_code)
    except click.ClickException as exc:
        exc.show()
        sys.exit(exc.exit_code)
    return cast(VLLM.Backend, ctx.params["backend"]), bool(ctx.params.get("compaction", False))


def parse_backend(argv: Sequence[str] | None = None) -> VLLM.Backend:
    return _parse(argv, compaction=False)[0]


def parse_e2e_args(argv: Sequence[str] | None = None) -> tuple[VLLM.Backend, bool]:
    return _parse(argv, compaction=True)
