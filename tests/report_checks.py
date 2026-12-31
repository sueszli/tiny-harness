def assert_in_order(text: str, *needles: str) -> None:
    pos = 0
    for needle in needles:
        found = text.find(needle, pos)
        assert found != -1, f"missing {needle!r} after offset {pos} in:\n{text}"
        pos = found + len(needle)


def assert_consecutive(text: str, *lines: str) -> None:
    non_empty = [line.strip() for line in text.splitlines() if line.strip()]
    for start in range(len(non_empty) - len(lines) + 1):
        if all(actual == expected for actual, expected in zip(non_empty[start:], lines)):
            return
    assert False, f"missing consecutive lines {lines!r} in:\n{text}"
