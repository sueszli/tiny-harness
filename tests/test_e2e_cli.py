from typing import Any

import click
import pytest

from tests import e2e, e2e_model


@pytest.mark.parametrize(("argv", "expected"), [([], False), (["--compaction"], True)])
def test_e2e_main_forwards_args(monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: bool) -> None:
    seen: list[bool] = []
    monkeypatch.setattr(e2e, "Validations", lambda *, compaction=False: seen.append(compaction))
    e2e.main(argv)
    assert seen == [expected]


def test_model_main_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[bool] = []
    monkeypatch.setattr(e2e_model, "ModelValidation", lambda: seen.append(True))
    e2e_model.main([])
    assert seen == [True]


def test_model_main_rejects_compaction() -> None:
    with pytest.raises(click.NoSuchOption, match="--compaction"):
        e2e_model.main(["--compaction"])


@pytest.mark.parametrize("module", [e2e, e2e_model])
@pytest.mark.parametrize(("argv", "exc_type", "pattern"), [(["--backend", "cpu"], click.NoSuchOption, "--backend"), (["--backend", "gpu"], click.NoSuchOption, "--backend"), (["--back", "gpu"], click.NoSuchOption, "--back"), (["gpu"], click.UsageError, r"unexpected extra argument \(gpu\)")])
def test_invalid_args(module: Any, argv: list[str], exc_type: type[click.ClickException], pattern: str) -> None:
    with pytest.raises(exc_type, match=pattern):
        module.main(argv)
