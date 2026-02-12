"""Load prompt strings from prompts.txt. Variable name on its own line (UPPER_SNAKE), content until next variable."""
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "prompts.txt"
_CACHE = None


def _load():
    global _CACHE
    if _CACHE is not None:
        return
    _CACHE = {}
    if not _PATH.exists():
        return
    lines = _PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line and line.replace("_", "").isalnum() and line.isupper():
            var = line
            i += 1
            parts = []
            while i < len(lines):
                n = lines[i].strip()
                if n and n.replace("_", "").isalnum() and n.isupper():
                    break
                parts.append(lines[i])
                i += 1
            _CACHE[var] = "\n".join(parts).strip()
        else:
            i += 1


def get_prompt(name: str) -> str:
    """Return prompt for name (e.g. query_system -> QUERY_SYSTEM block)."""
    _load()
    return _CACHE.get(name.upper().replace(" ", "_"), "")
