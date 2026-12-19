from __future__ import annotations

from typing import Any, Dict, Optional

_PROGRESS_KEYS = frozenset(
    {
        "last_epoch",
        "_last_lr",
        "_step_count",
        "best",
        "num_bad_epochs",
        "cooldown_counter",
    }
)


def restore_scheduler_progress(scheduler: Any, state_dict: Optional[Dict[str, Any]]) -> None:

    if scheduler is None or not state_dict:
        return

    current = scheduler.state_dict()
    merged: Dict[str, Any] = {}
    for key in set(current) | set(state_dict):
        if key in _PROGRESS_KEYS and key in state_dict:
            merged[key] = state_dict[key]
        elif key in current:
            merged[key] = current[key]
        else:
            merged[key] = state_dict[key]
    scheduler.load_state_dict(merged)
