from typing import Any

import click
import pytest

from tests import e2e, e2e_model
from tiny_harness.llms.vllm import VLLM


@pytest.mark.parametrize(("argv", "expected"), [([], ("cpu", False)), (["--backend", "cpu"], ("cpu", False)), (["--backend", "gpu"], ("gpu", False)), (["--compaction"], ("cpu", True)), (["--backend", "gpu", "--compaction"], ("gpu", True))])
def test_e2e_main_forwards_args(monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: tuple[VLLM.Backend, bool]) -> None:
    seen: list[tuple[VLLM.Backend, bool]] = []
    monkeypatch.setattr(e2e, "Validations", lambda *, backend="cpu", compaction=False: seen.append((backend, compaction)))
    e2e.main(argv)
    assert seen == [expected]


@pytest.mark.parametrize(("argv", "expected"), [([], "cpu"), (["--backend", "cpu"], "cpu"), (["--backend", "gpu"], "gpu")])
def test_model_main_forwards_backend(monkeypatch: pytest.MonkeyPatch, argv: list[str], expected: VLLM.Backend) -> None:
    seen: list[VLLM.Backend] = []
    monkeypatch.setattr(e2e_model, "ModelValidation", lambda *, backend="cpu": seen.append(backend))
    e2e_model.main(argv)
    assert seen == [expected]


def test_model_main_rejects_compaction() -> None:
    with pytest.raises(click.NoSuchOption, match="--compaction"):
        e2e_model.main(["--compaction"])


@pytest.mark.parametrize("module", [e2e, e2e_model])
@pytest.mark.parametrize(("argv", "exc_type", "pattern"), [(["--backend", "tpu"], click.BadParameter, r"'tpu' is not one of"), (["--back", "gpu"], click.NoSuchOption, "--back"), (["gpu"], click.UsageError, r"unexpected extra argument \(gpu\)")])
def test_invalid_backend(module: Any, argv: list[str], exc_type: type[click.ClickException], pattern: str) -> None:
    with pytest.raises(exc_type, match=pattern):
        module.main(argv)
