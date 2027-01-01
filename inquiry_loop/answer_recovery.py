"""Tool-free answer recovery. All text here is transient until the answer is complete."""
from dataclasses import dataclass
import json
import re

from inquiry_loop.token_budget import omit_turns


# A fragment with an ambiguous boundary is unsafe to resend as assistant prose.
_MARKUP = re.compile(r"<(?:/?(?:think|analysis|reasoning|tool_call|function_call|tool_response|tools|function)\b|\|)"
                     r"|\[(?:TOOL_CALLS|/THINK)\]|\b(?:tool_calls?|function_call)\s*[:(]", re.I)
_STRUCTURED = re.compile(r'^\s*(?:\[(?!S\d+\])|\{|<\??\w|~~~|```|(?:def |class |import |from \w+ import |#!))')
_CONTINUE = ("Continue the unfinished answer directly from its last character. Return only the missing "
             "ending, including any necessary leading whitespace. Do not repeat the answer or use tools.")
_REGENERATE = ("Give a brief final answer using only the available information. Do not use tools. "
               "State what remains unknown or unfinished. Do not claim unverified actions.")


def asks_for_tools(messages):
    """Only standalone inventory questions, never a request to perform a task."""
    if not messages or messages[-1].get("role") != "user":
        return False
    text = messages[-1].get("content")
    return isinstance(text, str) and bool(re.fullmatch(
        r"(?i)(?:please )?(?:(?:what|which) tools (?:do you have(?: available)?|"
        r"are available(?: to you)?|can you use)|(?:list|show)(?: me)? (?:your (?:available )?|(?:the )?available )tools)[?.!]*", " ".join(text.split())))


def prose(text):
    return (isinstance(text, str) and bool(text.strip()) and not _MARKUP.search(text)
            and not _STRUCTURED.match(text) and text.count("```") % 2 == 0
            and not re.search(r'(?m)^\s*\{\s*"|"(?:tool_calls?|function_call)"\s*:', text))


def join_answer(prefix, ending):
    """Return None on no progress. Preserve short matches that may be intentional."""
    if not ending.strip() or prefix.strip().endswith(ending.strip()) or (
            len(ending.strip()) >= 12 and ending.strip() in prefix):
        return None
    # Only a unique exact multiword suffix can be removed safely.
    for size in range(min(len(prefix), len(ending), 2048), 11, -1):
        overlap = ending[:size]
        if prefix.endswith(overlap) and len(overlap.split()) >= 2 and prefix.count(overlap) == 1:
            ending = ending[size:]
            break
    if not ending.strip():
        return None
    return prefix + ending


@dataclass(frozen=True)
class AnswerRecovery:
    prefix: str
    mode: str

    @classmethod
    def plan(cls, error, mode):
        if not mode or not error.length_stop or error.cause == "context":
            return None
        if error.response_kind == "text" and prose(error.partial_text):
            return cls(error.partial_text, mode)
        if error.regenerable:
            return cls("", mode)
        return None

    def prompt(self, messages, error):
        # Use exactly the context that produced the prefix, including tool observations.
        prompt = omit_turns(messages, error.budget_stats.get("history_turns_omitted", 0))
        if not self.prefix:
            if prompt and prompt[0]["role"] == "system":
                return [{**prompt[0], "content": prompt[0]["content"] + "\n" + _REGENERATE}, *prompt[1:]]
            return [{"role": "system", "content": _REGENERATE}, *prompt]
        instruction = _CONTINUE
        if self.mode == "research":
            instruction += " Keep using the supplied citation IDs."
        if self.mode == "code":
            instruction += " Only report work supported by the existing observations."
        return [*prompt, {"role": "assistant", "content": self.prefix[-2048:]},
                {"role": "user", "content": instruction}]

    @staticmethod
    def with_tool_inventory(messages, schemas):
        if not asks_for_tools(messages) or not isinstance(schemas, (list, tuple)):
            return messages
        catalog = [{k: fn[k] for k in ("name", "description") if k in fn}
                   for tool in schemas if isinstance(tool, dict)
                   and isinstance(fn := tool.get("function"), dict) and fn.get("name")]
        if not catalog:
            return messages
        # Keep metadata as data, never register executable tools on a retry.
        note = ("Tool inventory for the original request (reference only, no calls): "
                + json.dumps(catalog, ensure_ascii=False))
        return [*messages[:-1], dict(messages[-1], content=messages[-1]["content"] + "\n" + note)]

    def assemble(self, ending):
        if not prose(ending):
            return None
        if not self.prefix:
            return ending
        answer = join_answer(self.prefix, ending)
        return answer if prose(answer) else None
