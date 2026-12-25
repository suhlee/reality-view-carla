#!/usr/bin/env python3
"""run_inference.py with matching scale activation override.

Training arms cap scale via model.activations.scale_max (+ shift compensation).
The released inference CLI builds KelvinModelConfig with default activations
(scale_max=0.045, effective 0.30m), which would silently uncap a capped model.
This wrapper overrides the GaussiansActivationConfig field defaults from env
SIZECAP_SCALE_MAX / SIZECAP_SHIFT before delegating to the official CLI, so
train and inference activations match exactly. No instant-nurec source edits.
"""
import os, sys
sys.path.insert(0, os.path.expanduser("~/carla-work/instant-nurec"))
from instant_nurec.config_schema.models import GaussiansActivationConfig

scale_max = float(os.environ["SIZECAP_SCALE_MAX"])
shift = float(os.environ["SIZECAP_SHIFT"])
GaussiansActivationConfig.model_fields["scale_max"].default = scale_max
GaussiansActivationConfig.model_fields["scale_shift_log_ratio"].default = shift
GaussiansActivationConfig.model_rebuild(force=True)  # pydantic caches defaults in core schema
probe = GaussiansActivationConfig()
assert probe.scale_max == scale_max and probe.scale_shift_log_ratio == shift, probe
print(f"SIZECAP_ACTIVATIONS scale_max={probe.scale_max} shift={probe.scale_shift_log_ratio} "
      f"effective_cap_m={probe.scale_max/0.15:.3f}", flush=True)

sys.argv[0] = "run_inference.py"
from instant_nurec.cli import main
if __name__ == "__main__":
    main()
