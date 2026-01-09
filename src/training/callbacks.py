from __future__ import annotations
import time
from transformers import TrainerCallback

class ETAProgressCallback(TrainerCallback):
    def __init__(self):
        self.start = None
    def on_train_begin(self, args, state, control, **kwargs):
        self.start = time.time()
    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs or self.start is None:
            return
        step = state.global_step
        max_steps = state.max_steps
        elapsed = time.time() - self.start
        if step > 0 and max_steps:
            sps = step / max(elapsed, 1e-6)
            eta = int((max_steps - step) / max(sps, 1e-6))
            pct = 100.0 * step / max_steps
            print(f"[train] {pct:6.2f}% step={step}/{max_steps} steps_per_s={sps:.4f} eta={eta}s")
