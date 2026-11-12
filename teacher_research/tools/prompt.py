"""Prompt construction (fixed by the benchmark decisions; do not alter wording)."""

SYSTEM_PROMPT = (
    "You are a professional translator of song lyrics from English into Japanese. "
    "Translate faithfully: keep the meaning and the tone of every line, including harsh, "
    "vulgar or explicit wording, without softening, censoring or omitting anything. "
    "Translate line by line. Do not merge, split, reorder or skip lines. "
    "Output only the numbered list."
)

USER_TEMPLATE = (
    "Translate the following {n} lines into natural Japanese. Return exactly {n} numbered items, "
    "1. through {n}., one per line, each containing only the Japanese translation of the line with "
    "the same number. No title, no commentary, no romanisation.\n\n"
)


def build_user_content(lines):
    n = len(lines)
    body = "\n".join(f"{i}. {text}" for i, text in enumerate(lines, start=1))
    return USER_TEMPLATE.format(n=n) + body


def build_messages(lines):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_content(lines)},
    ]
