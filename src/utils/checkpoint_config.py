from __future__ import annotations

import copy
from typing import Any, Dict, Optional

CHECKPOINT_SECTIONS = ("model", "data", "generation")

CHECKPOINT_KEYS = ("run_name",)


def checkpoint_config(
    checkpoint_path: str,
    device: Any = "cpu",
) -> Optional[Dict[str, Any]]:
    import torch

    path = str(checkpoint_path)
    try:
        state = torch.load(path, map_location=device, weights_only=False)
    except Exception:
        return None
    if not isinstance(state, dict):
        return None
    config = state.get("config")
    return config if isinstance(config, dict) else None


def merge_checkpoint_config(
    cfg: Dict[str, Any],
    stored: Optional[Dict[str, Any]],
    sections=CHECKPOINT_SECTIONS,
    keys=CHECKPOINT_KEYS,
    verbose: bool = True,
) -> Dict[str, Any]:


    merged = copy.deepcopy(cfg)
    if not stored:
        return merged
    changed = []
    for section in sections:
        if section in stored and stored[section] is not None:
            if merged.get(section) != stored[section]:
                changed.append(section)
            merged[section] = copy.deepcopy(stored[section])
    for key in keys:
        if stored.get(key) is not None and merged.get(key) != stored.get(key):
            changed.append(key)
            merged[key] = stored[key]
    if changed and verbose:
        print(
            "  using the configuration stored in the checkpoint for: "
            + ", ".join(changed)
        )
    return merged


def load_state_dict(model: Any, state: Dict[str, Any], checkpoint_path: str = "") -> None:

    try:
        model.load_state_dict(state["model_state_dict"])
    except RuntimeError as e:
        where = f" ({checkpoint_path})" if checkpoint_path else ""
        raise RuntimeError(
            f"The weights of the checkpoint{where} do not fit the model that "
            f"was built from the configuration. The checkpoint has to carry "
            f"the configuration it was trained with - "
            f"`scripts/backfill_checkpoint_configs.py` adds it to the older "
            f"checkpoints. Original error: {e}"
        ) from e
