from typing import Any, Tuple, List, Dict


def normalize_tools_schema(tools: Any) -> Tuple[List[Dict], bool]:
    """Ensure tools use the nested function schema expected by OpenAI-compatible servers.

    Accepts entries like {type:'function', name:'...', parameters:{...}} and converts them to
    {"type":"function", "function": {"name":..., "parameters":...}}.

    Returns (normalized_tools, changed: bool).
    """
    out: List[Dict] = []
    changed = False
    for t in (tools or []):
        if isinstance(t, dict) and t.get("type") == "function":
            if isinstance(t.get("function"), dict):
                out.append(t)  # already nested
            else:
                fn = {}
                for k in ("name", "description", "parameters", "strict"):
                    if k in t:
                        fn[k] = t[k]
                out.append({"type": "function", "function": fn})
                changed = True
        else:
            out.append(t)
    return out, changed

