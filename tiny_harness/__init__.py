import importlib
import sys
from typing import Any


def __getattr__(name: str) -> Any:
    if name == "PdfOcr":
        return importlib.import_module("tiny_harness.utils.ocr").PdfOcr
    return object.__getattribute__(sys.modules[__name__], name)
