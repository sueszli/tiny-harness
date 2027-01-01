import sys
from collections.abc import Sequence

import click


def run_cli(cmd: click.Command, argv: Sequence[str] | None = None) -> None:
    try:
        cmd.main(args=None if argv is None else list(argv), prog_name=cmd.name, standalone_mode=False)
    except click.ClickException as err:
        err.show()
        sys.exit(err.exit_code)
    except click.exceptions.Exit as err:
        if err.exit_code:
            sys.exit(err.exit_code)
