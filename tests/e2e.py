import json
import random
import re
import sys
import tempfile
import time
from collections.abc import Sequence
from itertools import zip_longest
from pathlib import Path
from typing import get_args

import click

from tests.conftest import require_compute_node
from tiny_harness.llms.vllm import VLLM, Qwen9B
from tiny_harness.main import ExecutionLoop
from tiny_harness.sandbox import Sandbox
from tiny_harness.tools.compact import Compact
from tiny_harness.tools.read import Read


class Validations:
    @staticmethod
    def _write_and_run(model: VLLM) -> None:
        cwd = Path(tempfile.mkdtemp(prefix="e2e-"))
        start = time.time()
        steps = list(ExecutionLoop(model, "Write fib.py with a function fib(n) where fib(0) == 0 and fib(1) == 1, and make it print fib(10) when run. Run it to verify the result.", Sandbox(cwd)))

        code, out = Sandbox(cwd)(["python3", "fib.py"], 30)
        assert code == 0 and out.strip() == b"55"
        assert any(name == "bash" for step in steps for name, _ in step.reply.calls)
        print(f"PASS write+run: {len(steps)} steps, {time.time() - start:.0f}s")

    @staticmethod
    def _edit(model: VLLM) -> None:
        cwd = Path(tempfile.mkdtemp(prefix="e2e-"))
        (cwd / "stats.py").write_text("def mean(xs):\n    return sum(xs) / (len(xs) + 1)\n\n\nprint(mean([1, 2, 3]))\n")
        start = time.time()
        steps = list(ExecutionLoop(model, "stats.py prints the wrong mean. First call the read tool on stats.py, then fix the bug with the edit tool, then run it with bash to verify the result. All three tools are required.", Sandbox(cwd)))

        code, out = Sandbox(cwd)(["python3", "stats.py"], 30)
        assert code == 0 and out.strip() == b"2.0"
        used = {name for step in steps for name, _ in step.reply.calls}
        assert "read" in used
        assert any(result.startswith("edited") for step in steps for result in step.outputs)
        print(f"PASS read+edit: {len(steps)} steps, {time.time() - start:.0f}s")

    @staticmethod
    def _two_agents(model: VLLM) -> None:
        start = time.time()
        shared, own_a, own_b = (Path(tempfile.mkdtemp(prefix="e2e-")) for _ in range(3))
        counts = []
        for sandbox_a, sandbox_b in ((Sandbox(shared),) * 2, (Sandbox(own_a), Sandbox(own_b))):
            turns = list(zip_longest(ExecutionLoop(model, 'Write a.txt containing "alpha".', sandbox_a), ExecutionLoop(model, 'Write b.txt containing "beta".', sandbox_b)))
            assert all(step is None or step.error is None for turn in turns for step in turn)
            counts.append(len(turns))
        assert sorted(p.name for p in shared.iterdir()) == ["a.txt", "b.txt"]
        assert [p.name for p in own_a.iterdir()] == ["a.txt"] and [p.name for p in own_b.iterdir()] == ["b.txt"]
        assert (shared / "a.txt").read_text().strip() == (own_a / "a.txt").read_text().strip() == "alpha"
        assert (shared / "b.txt").read_text().strip() == (own_b / "b.txt").read_text().strip() == "beta"
        print(f"PASS two agents: {counts[0]} turns shared, {counts[1]} turns separate, {time.time() - start:.0f}s")

    @staticmethod
    def _write_compaction_logs(cwd: Path, files: int) -> tuple[set[str], int]:
        rng = random.Random(0)
        words = "river stone apple cloud window paper garden silver motor candle forest yellow bridge pocket letter summer engine marble violin lantern".split()
        texts: set[str] = set()
        expected = 0
        for i in range(1, files + 1):
            lines = [" ".join(rng.choices(words, k=6)) for _ in range(400)]
            secret = rng.randint(100, 999)
            lines[rng.randrange(len(lines))] = f"the secret of this file is {secret}"
            expected += secret
            text = "\n".join(lines)
            texts.add(text)
            (cwd / f"log-{i:02}.txt").write_text(text + "\n")
        return texts, expected

    @staticmethod
    def _compaction(model: VLLM) -> None:
        cwd = Path(tempfile.mkdtemp(prefix="e2e-"))
        files = 20
        texts, expected = Validations._write_compaction_logs(cwd, files)
        task = f'Find the sum of the secrets in log-01.txt through log-{files:02}.txt. Each file has 400 lines and one line saying \'the secret of this file is N\'.\nBegin with read({{"path": "log-01.txt", "offset": 1, "limit": 400}}). Read each file exactly once in ascending order. Use one read call per turn with offset=1 and limit=400 every time. Record each result as filename=value.\nCall compact immediately after log-05.txt, log-10.txt, and log-15.txt. In the summary, include every filename=value pair collected since log-01.txt and the next filename to read (log-06.txt, log-11.txt, or log-16.txt, respectively).\nWhen a compact summary is present, use its pairs as saved results and read its next filename. Continue in order without rereading saved files.\nAfter reading log-{files:02}.txt, stop calling tools and answer directly with the sum of all {files} secrets.'
        start = time.time()
        steps = list(ExecutionLoop(model, task, Sandbox(cwd), max_steps=150, tools=[Read, Compact]))
        assert steps[-1].error is None
        answer = steps[-1].reply.content
        compactions = sum(step.compacted for step in steps)
        assert compactions
        reads = {result for step in steps for (name, _), result in zip(step.reply.calls, step.outputs) if name == "read"}
        fully_read = len(texts & reads)
        assert fully_read == files, f"Fully read {fully_read}/{files} files from {len(reads)} distinct read results and {compactions} compactions"
        correct = bool(re.search(rf"\b{expected}\b", re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer)))
        print(f"sum expected {expected}, answer {answer!r}, {'right' if correct else 'wrong'}")
        if not correct:
            for step in steps:
                if step.compacted:
                    print(step.outputs[0])
        assert correct, f"expected the sum {expected}, got {answer!r}"
        print(f"PASS compaction: {len(steps)} steps, {compactions} compactions, {time.time() - start:.0f}s")

    @staticmethod
    def _lean(model: VLLM) -> None:
        cwd = Path(tempfile.mkdtemp(prefix="e2e-"))
        start = time.time()
        steps = list(ExecutionLoop(model, "First call write to create proof.lean containing a complete Lean 4 proof. Use the exact theorem statement `theorem add_zero' (n : Nat) : n + 0 = n` (keep the trailing apostrophe in add_zero') and append a proof using rfl. No imports or sorry. Then call compile_lean with identical source. Both calls are required.", Sandbox(cwd), max_steps=20))

        code, out = Sandbox(cwd)(["lean", "proof.lean"], 60)
        assert code == 0 and b"sorry" not in out, f"Lean exited with code {code}\n{out.decode(errors='replace')}"
        proof = (cwd / "proof.lean").read_text().strip()
        assert "theorem add_zero'" in proof
        assert any(name == "compile_lean" and str(arguments.get("source", "")).strip() == proof and output == json.dumps(["ok", ""]) for step in steps for (name, arguments), output in zip(step.reply.calls, step.outputs))
        print(f"PASS lean: {len(steps)} steps, {time.time() - start:.0f}s")

    def __new__(cls, *, backend: VLLM.Backend = "cpu", compaction: bool = False) -> None:
        require_compute_node()
        if compaction:
            with Qwen9B(backend=backend, max_model_len=32768, max_tokens=8192) as model:
                Validations._compaction(model)
            return
        with Qwen9B(backend=backend, enable_thinking=False, max_model_len=16384, max_tokens=4096) as model:
            Validations._write_and_run(model)
            Validations._edit(model)
            Validations._two_agents(model)
            Validations._lean(model)


@click.command(name="e2e")
@click.option("--backend", type=click.Choice(tuple(sorted(get_args(VLLM.Backend)))), default="cpu")
@click.option("--compaction", is_flag=True, default=False)
def _cli(backend: VLLM.Backend, compaction: bool) -> None:
    Validations(backend=backend, compaction=compaction)


def main(argv: Sequence[str] | None = None) -> None:
    try:
        _cli.main(args=None if argv is None else list(argv), prog_name=_cli.name, standalone_mode=False)
    except click.ClickException as err:
        err.show()
        sys.exit(err.exit_code)


if __name__ == "__main__":
    main()
