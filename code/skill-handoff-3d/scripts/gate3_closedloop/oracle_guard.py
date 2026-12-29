"""CALVIN task queries are legal only during the end-of-subtask evaluation RPC."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

_EVAL = ContextVar("gate3_eval", default=False)
_READS = ContextVar("gate3_online_reads", default=0)


def online_reads():
    return _READS.get()


def _check(key):
    name = str(key).lower()
    if ("oracle" in name or "get_task_info" in name or name == "achieved_tasks") and not _EVAL.get():
        _READS.set(online_reads() + 1)
        raise RuntimeError(f"online oracle read blocked: {key}")


class OracleGuard:
    """Gate the actual worker task object, including both CALVIN entry points."""
    def __init__(self, payload):
        self.__payload = payload

    def get_task_info(self, *args, **kwargs):
        _check("get_task_info")
        return self.__payload.get_task_info(*args, **kwargs)

    def get_task_info_for_set(self, *args, **kwargs):
        _check("get_task_info_for_set")
        return self.__payload.get_task_info_for_set(*args, **kwargs)

    def __getitem__(self, key):
        _check(key)
        value = self.__payload[key]
        return OracleGuard(value) if isinstance(value, dict) else value

    def get(self, key, default=None):
        _check(key)
        return self[key] if key in self.__payload else default


@contextmanager
def eval_only_oracle_context():
    token = _EVAL.set(True)
    try:
        yield
    finally:
        _EVAL.reset(token)
