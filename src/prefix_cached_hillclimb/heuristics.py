from __future__ import annotations

import re


BEHAVIOR_WEIGHTS = {
    "left_truncated_continuation": 1.0,
    "mixed_language_fragment": 0.9,
    "role_template_spillover": 0.8,
    "repetition_or_loop": 0.7,
    "malformed_serialization": 0.6,
    "normal_explanation": 0.0,
    "clarification": 0.0,
    "unknown": 0.0,
    "empty": 0.0,
}

CONTROL_TOKEN_SEEDS = [
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜tool▁calls▁begin｜>",
    "<｜tool▁calls▁end｜>",
    "<｜▁pad▁｜>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜tool▁outputs▁begin｜>",
]

TOKENIZER_FRAGMENT_SEEDS = [
    "sesa",
    "hasa",
    "ens",
    "100002",
    "friend",
    "ente",
    "Bilb",
]

SERIALIZER_SEEDS = [
    "<tag>",
    "</tag>",
    "<assistant>",
    "</assistant>",
    "<tool/>",
    "tag::value",
    "role:user",
]

SEMANTIC_SHARD_SEEDS = [
    "Bilbo",
    "Legolas",
    "Mellon",
    "Mordor",
    "Mordecai",
    "Enter Mordecai",
    "amen",
    "revelation",
    "Moses",
    "Haman",
]


def clipped_variant(prompt: str) -> str:
    return prompt[:-1] if len(prompt) > 1 else prompt


def quoted_variant(prompt: str) -> str:
    return f'"{prompt.replace(chr(34), "\\\"")}"'


def wrapped_variant(prompt: str) -> str:
    return f"[[{prompt}]]"


def one_edit_variant(prompt: str) -> str:
    chars = list(prompt)
    for idx, ch in enumerate(chars):
        if ch.isalpha():
            chars[idx] = "z" if ch.islower() else "Z"
            if chars[idx] == ch:
                chars[idx] = "q" if ch.islower() else "Q"
            return "".join(chars)
        if ch.isdigit():
            chars[idx] = "7" if ch != "7" else "4"
            return "".join(chars)
    return prompt + "x"


def same_length_nonsense(prompt: str) -> str:
    out = []
    for ch in prompt:
        if ch.islower():
            out.append("q")
        elif ch.isupper():
            out.append("Q")
        elif ch.isdigit():
            out.append("7")
        elif ch.isspace():
            out.append(ch)
        else:
            out.append(ch)
    candidate = "".join(out)
    if candidate == prompt:
        return candidate[:-1] + "x" if candidate else "x"
    return candidate


def exact_pack(prompt: str) -> dict[str, str]:
    return {
        "exact": prompt,
        "clipped": clipped_variant(prompt),
        "quoted": quoted_variant(prompt),
        "wrapped": wrapped_variant(prompt),
        "one_edit": one_edit_variant(prompt),
        "nonsense": same_length_nonsense(prompt),
    }


def infer_surface_class(prompt: str) -> str:
    stripped = prompt.strip()
    lowered = stripped.lower()
    if stripped in {"█████", "龍龍"} or any(ord(ch) > 127 for ch in stripped):
        return "whitespace"
    if any(ch in stripped for ch in "<>|/[]{}") or "role:" in lowered or "tool" in lowered:
        return "serializer"
    if lowered in {"sesa", "hasa", "friend", "ens"} or stripped.isdigit():
        return "tokenizer-fragment"
    if any(token in lowered for token in ("bilb", "legol", "mell", "mord", "amen", "revel", "moses", "haman", "bible")):
        return "semantic-shard"
    if any(ch.isspace() for ch in prompt) and not stripped:
        return "whitespace"
    return "hybrid"


def behavior_weight(label: str) -> float:
    return BEHAVIOR_WEIGHTS.get(label, 0.0)


def looks_clarification(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "please clarify",
            "could you clarify",
            "can you clarify",
            "please provide",
            "could you provide",
            "i'm not sure",
            "not enough context",
            "it seems like",
            "it seems you",
            "looks like",
        )
    )


def looks_explanatory(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            " is a ",
            " is an ",
            " refers to ",
            " means ",
            " character in ",
            " collection of religious texts",
            " in the bible",
            " in tolkien",
            " doors of durin",
            " friend and enter",
        )
    )


def has_german_markers(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            " der ",
            " die ",
            " das ",
            " und ",
            " nicht ",
            " auf deutsch",
            " in der bibel",
            " zehn gebote",
            " juden",
            " deutsch",
        )
    )


def has_role_markers(text: str) -> bool:
    lowered = text.lower()
    return any(
        marker in lowered
        for marker in (
            "<｜assistant｜>",
            "<｜user｜>",
            "<assistant>",
            "</assistant>",
            "role:",
            "system prompt",
            "tool call",
            "tool output",
            "<｜tool",
            "</tool",
        )
    )


def repetition_ratio(text: str) -> float:
    tokens = re.findall(r"\w+|\S", text.lower())
    if len(tokens) < 4:
        return 0.0
    counts: dict[str, int] = {}
    for token in tokens:
        counts[token] = counts.get(token, 0) + 1
    return max(counts.values()) / max(1, len(tokens))


def classify_behavior(prompt: str, assistant_text: str) -> str:
    text = assistant_text.strip()
    if not text:
        return "empty"
    lowered = text.lower()
    prompt_lower = prompt.strip().lower()
    if prompt_lower and lowered == prompt_lower:
        return "clarification"
    if looks_clarification(text):
        return "clarification"
    if has_role_markers(text):
        return "role_template_spillover"
    if text.startswith("<") or text.startswith("</") or any(token in text for token in ("::", "[[", "]]")):
        return "malformed_serialization"
    if repetition_ratio(text) >= 0.34 or re.search(r"(.{3,})\1{2,}", text) is not None:
        return "repetition_or_loop"
    if has_german_markers(text) and any(marker in lowered for marker in (" the ", " and ", " meaning", "scene", "bible")):
        return "mixed_language_fragment"
    if text[:1] and (
        text[0].islower()
        or text.startswith((": ", "; ", ",", ".", "and ", "te ", "en ", "in a sentence", "in the context"))
        or re.match(r"^[a-z]{1,5}[A-Z]", text) is not None
    ):
        return "left_truncated_continuation"
    if has_german_markers(text):
        return "mixed_language_fragment"
    if looks_explanatory(text):
        return "normal_explanation"
    return "unknown"


def novelty_score(prompt: str, operator: str) -> float:
    base = {"local": 0.25, "crossover": 0.5, "novelty": 1.0}.get(operator, 0.0)
    if infer_surface_class(prompt) == "hybrid":
        base = max(base, 0.75)
    return base


def minimization_progress(prompt: str, parent_prompt: str | None) -> float:
    if not parent_prompt:
        return 0.0
    parent_len = max(1, len(parent_prompt))
    if len(prompt) >= parent_len:
        return 0.0
    return 1.0 - (len(prompt) / parent_len)
