import re
from typing import Any

from markdown_it import MarkdownIt

from tiny_harness.agents.agent import Agent
from tiny_harness.llms.model import Model
from tiny_harness.tools.run_lean import VerifyLeanTheorem


class LeanProver(Agent):
    _description = "Ask the model to prove one core Lean theorem, e.g. a goal that velvet_vcgen leaves, restated as a theorem of its own. Give one theorem ending in := by sorry, with every variable bound, e.g. (α : Type). It rewrites its proof from Lean's errors up to 4 times and returns the first that Lean accepts, with its helper theorems. Verify the complete source with compile_lean. Otherwise it returns the errors of each try. Core Lean only, no Velvet or Mathlib. May take a few minutes."
    _system_prompt = "You are an expert in Lean 4 theorem proving and proof decomposition.\n\nGiven a formal problem in Lean 4, your task is to:\n1. First, analyze and reason about how to decompose the proof into smaller lemmas\n2. Then, provide the complete proof with all necessary lemmas\n\nRequirements for the proof breakdown:\n- Break down the theorem into the smallest possible lemmas\n- Each lemma should ideally involve a single Lean 4 basic function operation\n- The introduced lemmas should not involve universe types\n- Ensure logical ordering: lemmas should be defined before they are used\n\nRequirements for the format of the proof:\n- The original theorem MUST be proved WITHOUT sorry (using the defined lemmas)\n- Each lemma should be proved with a complete proof if possible\n- Use the 'lemma' keyword for lemmas and the 'theorem' keyword for the original theorem\n- Wrap all proof code in ```lean code blocks"
    max_steps = 4

    def __new__(cls, statement: str, *, model: Model) -> str:
        statement = statement.strip()
        name = re.match(r"theorem\s+(\S+?)(?:\.\{|[\s(:{\[])", statement)
        assert name and statement.endswith("sorry"), "statement must be one theorem ending in := by sorry"
        messages: list[dict[str, Any]] = [{"role": "system", "content": cls._system_prompt}, {"role": "user", "content": f"Formal Problem:\n{statement}"}]
        errors = []
        for i in range(1, cls.max_steps + 1):
            reply = model(messages)
            tokens = MarkdownIt("zero").enable("fence").parse(reply + "\n") if "\0" not in reply else []
            blocks = [t.content for t in tokens if t.type == "fence" and t.info.strip().lower() in ("lean", "lean4") and t.map and t.map[1] - t.map[0] == t.content.count("\n") + 2]
            code = blocks[-1] if blocks else ""
            code = re.sub(r"\blemma\b", "theorem", re.sub(r"^(?:import|open) .*", "", code, flags=re.M)).strip()
            status, error = VerifyLeanTheorem(code, goal=statement, name=name[1])
            assert status != "infra", error
            if status == "ok":
                return f"proof verified:\n{code}"
            errors.append(f"try {i}: {error}")
            retry = [{"role": "assistant", "content": f"```lean\n{code[-2000:]}\n```"}, {"role": "user", "content": f"Lean rejected it:\n{error[-1000:]}\nReturn the complete corrected proof in a ```lean block."}]
            messages = [*messages[:2], *(retry if code else [])]
        return "no proof verified\n\n" + "\n\n".join(errors)
