import ast
import subprocess
from pathlib import Path


def test_no_raise_statements() -> None:
    root = Path(__file__).resolve().parents[1]
    files = subprocess.check_output(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "*.py"], cwd=root, text=True)
    violations = []
    for name in files.split("\0"):
        path = root / name
        if path.is_file() and not path.is_symlink():
            tree = ast.parse(path.read_bytes(), name)
            violations.extend(f"{name}:{node.lineno}" for node in ast.walk(tree) if isinstance(node, ast.Raise))
    assert not violations, "\n".join(violations)
