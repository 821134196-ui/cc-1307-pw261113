"""不可变输入快照与快照存储。

并发正确性的关键约定：

* ``create`` 一批样本会生成一个**全新的** Snapshot 对象，拿到旧快照的请求
  永远只看到旧样本 —— 输入变化不会原地修改任何东西。
* 每个快照持有自己的磁盘 run 文件和 GK 摘要；精确任务通过 ``pin`` 增加
  引用计数，任务结束前快照不会被 GC，任务也就不可能读到新样本。
* "用户切换精度"（approx -> refine exact）沿用原结果上的 ``snapshot_id``，
  若该快照已被回收则明确返回 ``STALE_SNAPSHOT`` 错误，要求重新提交，
  而不是悄悄用新快照的数据给旧结果补精度。
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass
from typing import List, Optional

from . import disk
from .gk import BudgetExhausted, GKSummary


@dataclass
class Snapshot:
    snapshot_id: int
    n: int
    created_at: float
    run_dir: str
    runs: List[disk.RunHandle]
    # reject 策略下摄入期不建摘要，此处为 None，查询时再从磁盘 run 重建
    sketch: Optional[GKSummary]
    # 摘要是否在摄入期触发过预算问题（spill 后停更）
    sketch_degraded: bool = False
    label: str = ""
    refs: int = 0
    pinned: int = 0

    @property
    def frozen_n(self) -> int:
        """摘要实际覆盖的样本数（freeze 后可能小于 n）。"""
        if self.sketch is None:
            return self.n
        return self.sketch.frozen_at_n if self.sketch.frozen else self.n


class SnapshotStore:
    def __init__(self, workroot: str):
        self.workroot = workroot
        os.makedirs(workroot, exist_ok=True)
        self._lock = threading.Lock()
        self._snaps: dict[int, Snapshot] = {}
        self._next_id = 1

    def _take_id(self) -> int:
        with self._lock:
            sid = self._next_id
            self._next_id += 1
            return sid

    def create(
        self,
        values,
        *,
        epsilon: float,
        tuple_budget: int,
        batch_size: int,
        budget_policy: str,
        label: str = "",
    ) -> Snapshot:
        """摄入样本并注册新快照。

        两条路径消费同一批数值但彼此独立：磁盘 run 始终完整（精确路径），
        GK 摘要受预算约束可能停更或放宽 epsilon（近似路径）。
        """
        snap_id = self._take_id()
        run_dir = os.path.join(self.workroot, f"snapshot_{snap_id:04d}")
        os.makedirs(run_dir, exist_ok=True)
        # reject 策略下摄入期完全不建摘要（省内存），查询时再从 run 重建
        sketch: Optional[GKSummary] = (
            None if budget_policy == "reject"
            else GKSummary(epsilon=epsilon, tuple_budget=tuple_budget)
        )
        degraded = False
        runs: List[disk.RunHandle] = []
        batch: List[float] = []
        run_seq = 0
        total = 0

        def flush_batch() -> None:
            nonlocal batch, run_seq
            if not batch:
                return
            batch.sort()
            path = os.path.join(run_dir, f"run_{run_seq:05d}.txt")
            with disk.RunWriter(path) as w:
                w.write_sorted(batch)
            runs.append(w.close())
            run_seq += 1
            batch = []

        for v in values:
            v = float(v)
            total += 1
            batch.append(v)
            if len(batch) >= batch_size:
                flush_batch()

            if sketch is None:
                continue  # reject：磁盘 run 已经在写，摄入期不碰摘要

            try:
                sketch.insert(v)
            except BudgetExhausted as exc:
                if budget_policy == "spill":
                    # 摘要停更：剩余样本只写磁盘，保证精确路径仍可事后补救
                    sketch.freeze()
                    degraded = True
                elif budget_policy == "widen":
                    sketch.widen(exc.widened_epsilon)
                    sketch.insert(v)  # 新 epsilon 下重试本元素
                else:  # pragma: no cover - reject 已在上方短路
                    raise
        flush_batch()

        # 摄入收尾：把摘要缓冲全部落进质心，让快照立即可查；
        # 最后一批可能触发预算，按既定策略再处置一次
        if sketch is not None and not sketch.frozen and sketch.has_pending:
            try:
                sketch.compress()
            except BudgetExhausted as exc:
                if budget_policy == "spill":
                    sketch.freeze()
                    degraded = True
                elif budget_policy == "widen":
                    sketch.widen(exc.widened_epsilon)

        snap = Snapshot(
            snapshot_id=snap_id,
            n=total,
            created_at=time.time(),
            run_dir=run_dir,
            runs=runs,
            sketch=sketch,
            sketch_degraded=degraded,
            label=label,
        )
        with self._lock:
            self._snaps[snap_id] = snap
        return snap

    # ------------------------------------------------------------------ #
    def get(self, snapshot_id: int) -> Optional[Snapshot]:
        with self._lock:
            return self._snaps.get(snapshot_id)

    def latest(self) -> Optional[Snapshot]:
        with self._lock:
            if not self._snaps:
                return None
            return self._snaps[max(self._snaps)]

    def pin(self, snapshot_id: int) -> Snapshot:
        with self._lock:
            snap = self._snaps.get(snapshot_id)
            if snap is None:
                raise KeyError(snapshot_id)
            snap.pinned += 1
            snap.refs += 1
            return snap

    def release(self, snapshot_id: int) -> None:
        with self._lock:
            snap = self._snaps.get(snapshot_id)
            if snap is None:
                return
            snap.pinned = max(0, snap.pinned - 1)
            snap.refs = max(0, snap.refs - 1)

    def gc(self) -> List[int]:
        """回收没有任何引用且不是最新快照的旧快照（含磁盘文件）。"""
        with self._lock:
            latest_id = max(self._snaps) if self._snaps else None
            victims = [
                sid for sid, s in self._snaps.items()
                if sid != latest_id and s.refs == 0
            ]
            for sid in victims:
                s = self._snaps.pop(sid)
                shutil.rmtree(s.run_dir, ignore_errors=True)
            return victims

    def list_snapshots(self) -> List[Snapshot]:
        with self._lock:
            return sorted(self._snaps.values(), key=lambda s: s.snapshot_id)
