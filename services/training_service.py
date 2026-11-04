"""Safe, optional retraining: admin-token protected, one job at a time, trains ONLY on the configured
dataset file with the same fixed stratified split (so the held-out test set is preserved), never on uploads."""
from __future__ import annotations

import os
import shutil
import tempfile
import threading
import traceback
from pathlib import Path

from ml.train_model import ANALYTICS_FILE, METADATA_FILE, PIPELINE_FILE, run_training


class TrainingService:
    def __init__(self, config, on_done):
        self.config = config
        self.on_done = on_done
        self._lock = threading.Lock()
        self.state = {"status": "idle", "started_at": None, "finished_at": None, "message": None, "log": []}

    def status(self):
        return dict(self.state, log=self.state["log"][-15:])

    def start(self) -> bool:
        if not self._lock.acquire(blocking=False):
            return False
        import time
        self.state = {"status": "running", "started_at": time.time(), "finished_at": None, "message": None, "log": []}
        threading.Thread(target=self._run, daemon=True).start()
        return True

    def _run(self):
        import time
        tmp = None
        try:
            model_dir = Path(self.config["MODEL_DIR"])
            model_dir.mkdir(parents=True, exist_ok=True)
            tmp = Path(tempfile.mkdtemp(prefix="train_", dir=model_dir))
            run_training(self.config["DATA_PATH"], tmp, seed=self.config["RANDOM_SEED"], test_size=self.config["TEST_SIZE"],
                         cost_fn=self.config["COST_FALSE_NEGATIVE"], cost_fp=self.config["COST_FALSE_POSITIVE"],
                         log=lambda m: self.state["log"].append(str(m)))
            for f in (PIPELINE_FILE, ANALYTICS_FILE, METADATA_FILE):  # metadata last: it signals a complete set
                os.replace(tmp / f, model_dir / f)
            self.on_done()
            self.state.update(status="succeeded", message="Training finished and the new model is active.")
        except Exception as exc:
            traceback.print_exc()  # full detail stays in server logs only
            self.state.update(status="failed", message=f"Training failed ({type(exc).__name__}). Check server logs.")
        finally:
            self.state["finished_at"] = time.time()
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
            self._lock.release()
