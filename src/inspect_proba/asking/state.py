"""How the state, the material every question is about, appears in a prompt.

A dict such as {"article": ..., "headline": ...} is shown as one tagged
section per field (<article>...</article>), so long text keeps its line breaks
and quotes and each part stays labelled. Text is shown in a <material> section.
Anything else is shown as JSON.
"""

import json
from typing import Any

State = str | dict[str, Any] | list[Any]


def tagged(tag: str, value: Any) -> str:
    """One labelled section: the value between <tag> and </tag>."""
    body = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return f"<{tag}>\n{body}\n</{tag}>"


def render_state(state: State) -> str:
    """The state as prompt text."""
    if isinstance(state, dict):
        return "\n".join(tagged(field, value) for field, value in state.items())
    return tagged("material", state)
