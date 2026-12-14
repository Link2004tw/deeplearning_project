"""Read the configuration a checkpoint was trained with.

Every M2 checkpoint stores its own config in the payload (``config`` key).
That is the **authoritative** description of the model: a tuning trial can
change the architecture (the captioning grid searches the decoder width), and
the config file that was used for the *base* run would then build the wrong
model.

The helpers here merge the stored config into the config that was passed on
the command line, so that

* the model section always matches the checkpoint (no shape mismatch),
* the data section (splits, image size) is the one the run was trained with,
* everything else (e.g. the tracking section) stays under the control of the
  command-line config.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, Optional

# The sections that describe the *model* and the *data* have to come from the
# checkpoint; the rest (tracking, run names) may come from the config file.
CHECKPOINT_SECTIONS = ("model", "data", "generation")

# Top-level keys that the checkpoint also owns (the name of the run, so the
# metrics file of a tuning trial is not written under the base run's name).
CHECKPOINT_KEYS = ("run_name",)


def checkpoint_config(
    checkpoint_path: str,
    device: Any = "cpu",
) -> Optional[Dict[str, Any]]:
    """Return the config stored in a checkpoint, or ``None``."""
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
    """Return a copy of ``cfg`` whose model/data sections come from ``stored``.

    Args:
        cfg: the config that was loaded from the command line.
        stored: the config stored in the checkpoint (may be ``None``).
        sections: the sections that the checkpoint overrules.
        keys: the top-level keys that the checkpoint overrules.
        verbose: print what was replaced.

    Returns:
        The merged config (the input is not modified).
    """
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
    """Load the weights of a checkpoint into a model - with a clear error.

    A checkpoint whose weights do not fit the model means that the model was
    built from the wrong configuration (usually a checkpoint that does not
    carry its own config, evaluated with the config file of another run).
    The raw PyTorch error ("size mismatch for ...") does not say that, so it
    is replaced by a message that names the cause and the way out.
    """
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
