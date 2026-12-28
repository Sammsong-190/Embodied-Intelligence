"""Physical zero-online-Oracle guard."""
from __future__ import annotations

from contextlib import contextmanager

_EVAL = False
ONLINE_READS = 0


class OracleGuard:
    """Raise if decision code reads oracle fields while the eval context is closed."""

    def __init__(self, payload):
        object.__setattr__(self, "_payload", payload)

    def __getitem__(self, key):
        _check(key)
        value = self._payload[key]
        return OracleGuard(value) if isinstance(value, dict) else value

    def get(self, key, default=None):
        _check(key)
        if key not in self._payload:
            return default
        value = self._payload[key]
        return OracleGuard(value) if isinstance(value, dict) else value

    def get_task_info(self, *args, **kwargs):
        _check("oracle.get_task_info")
        fn = self._payload.get_task_info
        return fn(*args, **kwargs)

    def __getattr__(self, name):
        _check(name)
        return getattr(self._payload, name)


def _check(key) -> None:
    global ONLINE_READS
    name = str(key)
    if name.startswith("oracle") or name in {"get_task_info", "oracle_last", "oracle_steps", "oracle_any"}:
        if not _EVAL:
            ONLINE_READS += 1
            raise RuntimeError(f"online oracle read blocked: {name}")


@contextmanager
def eval_only_oracle_context():
    global _EVAL
    previous = _EVAL
    _EVAL = True
    try:
        yield
    finally:
        _EVAL = previous


def strip_oracle(raw: dict) -> dict:
    """Return a public view. Oracle keys stay unreachable outside eval context."""
    public = {}
    hidden = {}
    for key, value in raw.items():
        if str(key).startswith("oracle") or key in {"oracle", "oracle_info"}:
            hidden[key] = value
        elif isinstance(value, dict):
            public[key] = strip_oracle(value)
        else:
            public[key] = value
    public["_oracle_hidden"] = hidden
    return public


def read_oracle_for_eval(raw_or_public: dict):
    if not _EVAL:
        _check("oracle")
    if "oracle" in raw_or_public:
        return raw_or_public["oracle"]
    hidden = raw_or_public.get("_oracle_hidden") or {}
    if "oracle" in hidden:
        return hidden["oracle"]
    raise RuntimeError("oracle payload missing in eval context")
