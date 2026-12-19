"""Map provider text to an action without exposing the response in errors."""

import json
from typing import Any

from pydantic import ValidationError

from models import TriageAction


def parse_llm_response(response_text: str) -> dict[str, Any]:
    text = response_text.strip()
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        # Some models use a Markdown fence or a short preface.
        start = text.find("{")
        if start < 0:
            return {}
        try:
            data, _ = json.JSONDecoder().raw_decode(text[start:])
        except (ValueError, RecursionError):
            return {}
    return data if isinstance(data, dict) else {}


def dict_to_action(data: dict[str, Any]) -> TriageAction:
    """Keep valid partial credit when another field is malformed."""
    clean: dict[str, Any] = {}
    for key in TriageAction.model_fields:
        value = data.get(key)
        if not isinstance(value, str):
            continue
        try:
            field = TriageAction.model_validate({key: value})
        except ValidationError:
            continue
        clean[key] = getattr(field, key)
    return TriageAction.model_validate(clean)
