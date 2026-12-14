"""Scheduler helpers for training restarts.

A checkpoint stores the full scheduler state, and that state also contains the
*shape* of the schedule (``T_max`` for the cosine schedule, ``factor`` and
``patience`` for the plateau schedule, ...). Restoring that shape from a
checkpoint that was written by a run with a **different epoch budget** silently
replaces the schedule of the current run: resuming a 30-epoch run from a
1-epoch checkpoint restores ``T_max=1`` and the cosine schedule oscillates
between the base learning rate and ``min_lr`` every epoch.

The helpers here restore only the *progress* of a schedule (how far it got,
its best value, its last learning rates) and leave the shape to the current
configuration.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

# State keys that describe the progress of a schedule rather than its shape.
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
    """Restore a scheduler's progress without changing its shape.

    Args:
        scheduler: the scheduler of the current run (or ``None``).
        state_dict: the scheduler state saved in a checkpoint (or ``None``).
    """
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
