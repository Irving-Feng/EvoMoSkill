"""ScienceWorld task loader.

ScienceWorld has 30 tasks; each task has variations partitioned into
train/dev/test via `env.get_variations_train/dev/test()`. This loader
enumerates deterministic (task, variation) pairs across all tasks up to
a per-split cap, and emits SkillOpt items ready for rollout.

Items shape:
    {
      "id":            "<task>:<variation>",
      "task":          "<task-name>",
      "variation":     <int>,
      "task_type":     "<task-name>",  # ScienceWorld task names ARE the categories
    }

Splits:
    train_items ← get_variations_train()[:vars_per_task_train]
    val_items   ← get_variations_dev()[:vars_per_task_val]
    test_items  ← get_variations_test()[:vars_per_task_test]

Rollouts do NOT happen here — only enumeration. Rollouts are per-worker
ScienceWorldEnv instances in adapter.py.
"""
from __future__ import annotations

import os
from typing import Any

from skillopt.datasets.base import _SPLIT_ALIAS, SPLIT_NAMES, BaseDataLoader, BatchSpec


def _ensure_jdk4py_on_path() -> None:
    """Prepend jdk4py's bundled JVM to PATH/JAVA_HOME (idempotent).

    ScienceWorld shells out to `java`; jdk4py ships a compatible JVM as a
    Python-wheel dependency so callers don't need a system Java install.
    """
    if os.environ.get("_SKILLOPT_SCIENCEWORLD_JDK_READY") == "1":
        return
    try:
        from jdk4py import JAVA_HOME  # type: ignore
    except Exception:  # noqa: BLE001
        return
    java_home = str(JAVA_HOME)
    bin_dir = os.path.join(java_home, "bin")
    if bin_dir not in os.environ.get("PATH", "").split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("JAVA_HOME", java_home)
    os.environ["_SKILLOPT_SCIENCEWORLD_JDK_READY"] = "1"


class ScienceWorldLoader(BaseDataLoader):
    def __init__(
        self,
        *,
        vars_per_task_train: int = 2,
        vars_per_task_val: int = 1,
        vars_per_task_test: int = 3,
        num_tasks: int = 0,
        step_limit: int = 100,
        seed: int = 42,
        limit: int = 0,

        split_dir: str = "",
        data_path: str = "",
        split_mode: str = "",
        split_ratio: str = "",
        split_seed: int = 42,
        split_output_dir: str = "",
        **_ignored: Any,
    ) -> None:
        self.vars_per_task_train = int(vars_per_task_train)
        self.vars_per_task_val = int(vars_per_task_val)
        self.vars_per_task_test = int(vars_per_task_test)
        self.num_tasks = int(num_tasks or 0)
        self.step_limit = int(step_limit)
        self.seed = int(seed)
        self.limit = int(limit or 0)
        self._enumerated = False
        self.train_items: list[dict] = []
        self.val_items: list[dict] = []
        self.test_items: list[dict] = []

    def _enumerate(self) -> None:
        if self._enumerated:
            return
        _ensure_jdk4py_on_path()
        from scienceworld import ScienceWorldEnv

        env = ScienceWorldEnv("", envStepLimit=self.step_limit)
        task_names = env.get_task_names()
        if self.num_tasks:
            task_names = task_names[: self.num_tasks]

        train, val, test = [], [], []
        for task in task_names:
            env.load(task, 0)
            tr = env.get_variations_train()[: self.vars_per_task_train]
            dv = env.get_variations_dev()[: self.vars_per_task_val]
            ts = env.get_variations_test()[: self.vars_per_task_test]
            for v in tr:
                train.append({"id": f"{task}:{v}", "task": task, "variation": int(v),
                              "task_type": task, "split": "train"})
            for v in dv:
                val.append({"id": f"{task}:{v}", "task": task, "variation": int(v),
                            "task_type": task, "split": "val"})
            for v in ts:
                test.append({"id": f"{task}:{v}", "task": task, "variation": int(v),
                             "task_type": task, "split": "test"})
        if self.limit and self.limit > 0:
            train = train[: self.limit]
            val = val[: max(1, self.limit // 2)]
            test = test[: max(1, self.limit)]
        self.train_items = train
        self.val_items = val
        self.test_items = test
        self._enumerated = True

    def _load_from_split_dir(self, split_dir: str) -> bool:
        """Load train/val/test items from a pre-built split_dir.

        Each subdir's items.json must hold dicts with at least `task` and
        `variation` (int). Allows ScienceWorld to consume an externally
        built split (e.g. mirroring skilldelta) instead of enumerating.
        """
        import json
        import os
        split_dir = os.path.abspath(str(split_dir))
        if not os.path.isdir(split_dir):
            return False
        have_all = True
        for name in SPLIT_NAMES:
            if not os.path.isdir(os.path.join(split_dir, name)):
                have_all = False
                break
        if not have_all:
            return False
        loaded: dict[str, list[dict]] = {}
        for name in SPLIT_NAMES:
            p = os.path.join(split_dir, name, "items.json")
            if not os.path.isfile(p):
                loaded[name] = []
                continue
            with open(p, encoding="utf-8") as f:
                items = json.load(f)
            if not isinstance(items, list):
                raise ValueError(f"Expected JSON array in {p}, got {type(items).__name__}")

            norm = []
            for it in items:
                if "task" not in it or "variation" not in it:
                    continue
                norm.append({
                    "id": str(it.get("id") or f"{it['task']}:{it['variation']}"),
                    "task": str(it["task"]),
                    "variation": int(it["variation"]),
                    "task_type": str(it.get("task_type") or it["task"]),
                    "split": str(it.get("split") or name),
                })
            loaded[name] = norm
        self.train_items = loaded.get("train", [])
        self.val_items = loaded.get("val", [])
        self.test_items = loaded.get("test", [])
        self._enumerated = True
        print(f"  [ScienceWorldLoader] loaded from split_dir: "
              f"train={len(self.train_items)} val={len(self.val_items)} "
              f"test={len(self.test_items)}  ({split_dir})")
        return True



    def setup(self, cfg: dict) -> None:



        split_dir = str(cfg.get("split_dir") or "").strip()
        if split_dir and self._load_from_split_dir(split_dir):
            return
        self._enumerate()

    def get_train_size(self) -> int:
        self._enumerate()
        return len(self.train_items)

    def _pick_items(self, pool: list[dict], count: int, seed: int) -> list[dict]:
        import random
        rng = random.Random(int(seed))
        if count >= len(pool):
            return list(pool)
        return rng.sample(pool, count)

    def build_train_batch(self, batch_size: int, seed: int, **kwargs) -> BatchSpec:
        self._enumerate()
        n = int(batch_size or 8)
        items = self._pick_items(self.train_items, n, seed)
        return BatchSpec(phase="train", split="train", seed=int(seed),
                         batch_size=len(items), payload=items,
                         metadata={"items": items})

    def build_eval_batch(self, env_num: int, split: str, seed: int, **kwargs) -> BatchSpec:
        self._enumerate()


        canonical = _SPLIT_ALIAS.get(split, split)
        pool = self.val_items if canonical == "val" else self.test_items
        n = int(env_num or 0)
        if not n or n >= len(pool):
            items = list(pool)
        else:
            items = self._pick_items(pool, n, seed)
        return BatchSpec(phase="eval", split=split, seed=int(seed),
                         batch_size=len(items), payload=items,
                         metadata={"items": items})
