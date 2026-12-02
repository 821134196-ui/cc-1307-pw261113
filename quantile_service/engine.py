"""分位数服务引擎：近似即时返回 + 精确后台分批磁盘归并。

线程模型：所有快照/任务结构的变更都在 ``_lock`` 下完成；磁盘归并在单工
作线程上跑（通过队列串行化，便于演示中观察进度），归并期间对应快照被
``pin`` 住，因此输入如何切换都不影响在途任务的数据血缘。
"""

from __future__ import annotations

import math
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import disk
from .gk import BudgetExhausted, GKSummary
from .models import (
    ApproxResult,
    JobProgress,
    JobStatus,
    QuantileResult,
    ResultSource,
)
from .snapshot import Snapshot, SnapshotStore


class StaleSnapshotError(KeyError):
    """精度切换指向的快照已被回收 —— 绝不允许用新快照给旧结果补精度。"""


@dataclass
class _Job:
    progress: JobProgress
    snapshot_id: int
    quantile: float
    result: Optional[QuantileResult] = None


class BudgetPolicy:
    SPILL = "spill"      # 摘要停更、转磁盘，近似结果降级并自动排队精确任务
    WIDEN = "widen"      # 放宽 epsilon 压回预算，保证仍在但更宽
    REJECT = "reject"    # 拒绝摄入；查询时按需从磁盘 run 重建（放宽后）摘要


class QuantileService:
    def __init__(
        self,
        workroot: str,
        *,
        epsilon: float = 0.01,
        tuple_budget: int = 200,
        batch_size: int = 10_000,
        budget_policy: str = BudgetPolicy.SPILL,
    ):
        if budget_policy not in (BudgetPolicy.SPILL, BudgetPolicy.WIDEN, BudgetPolicy.REJECT):
            raise ValueError(f"unknown budget policy: {budget_policy}")
        self.store = SnapshotStore(workroot)
        self.epsilon = epsilon
        self.tuple_budget = tuple_budget
        self.batch_size = batch_size
        self.budget_policy = budget_policy

        self._lock = threading.Lock()
        self._jobs: Dict[str, _Job] = {}
        self._dedup: Dict[tuple, str] = {}
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._worker = threading.Thread(
            target=self._worker_loop, name="exact-merge", daemon=True
        )
        self._worker.start()

    # ------------------------------------------------------------------ #
    # 摄入：生成不可变快照
    # ------------------------------------------------------------------ #
    def load(self, values, label: str = "") -> Snapshot:
        return self.store.create(
            values,
            epsilon=self.epsilon,
            tuple_budget=self.tuple_budget,
            batch_size=self.batch_size,
            budget_policy=self.budget_policy,
            label=label,
        )

    def latest_snapshot(self) -> Optional[Snapshot]:
        return self.store.latest()

    # ------------------------------------------------------------------ #
    # 近似查询：即时返回，误差范围随结果一起给出
    # ------------------------------------------------------------------ #
    def approximate(self, q: float, snapshot_id: Optional[int] = None) -> QuantileResult:
        snap = self._resolve(snapshot_id)

        # reject 策略：摄入期没有摘要，首次查询时从该快照自己的磁盘 run 重建
        if snap.sketch is None:
            return self._approx_rebuild(snap, q)
        if snap.sketch.frozen:
            return self._approx_degraded(snap, q)

        value, r_lo, r_hi, v_lo, v_hi = snap.sketch.query(q)
        target = max(1, math.ceil(q * snap.frozen_n))
        approx = ApproxResult(
            value=value,
            quantile=q,
            rank_lo=r_lo,
            rank_hi=r_hi,
            target_rank=target,
            n=snap.frozen_n,
            epsilon=snap.sketch.epsilon,
            value_lo=v_lo,
            value_hi=v_hi,
            tuples_used=snap.sketch.size,
            tuple_budget=self.tuple_budget,
            source=ResultSource.APPROX,
            envelope_hard=snap.sketch.envelope_is_hard(q),
        )
        return approx.as_result(snap.snapshot_id)

    def _approx_degraded(self, snap: Snapshot, q: float) -> QuantileResult:
        """spill 路径：摘要在 freeze 时刻停更，正式保证失效，自动补精确任务。"""
        sketch = snap.sketch
        value, r_lo, r_hi, v_lo, v_hi = sketch.query(q)
        target = max(1, math.ceil(q * sketch.frozen_at_n))
        approx = ApproxResult(
            value=value,
            quantile=q,
            rank_lo=r_lo,
            rank_hi=r_hi,
            target_rank=target,
            n=sketch.frozen_at_n,
            epsilon=sketch.epsilon,
            value_lo=v_lo,
            value_hi=v_hi,
            tuples_used=sketch.size,
            tuple_budget=self.tuple_budget,
            source=ResultSource.APPROX_DEGRADED,
            envelope_hard=sketch.envelope_is_hard(q),
            note=(
                f"摘要在第 {sketch.frozen_at_n}/{snap.n} 个样本处耗尽预算并停更；"
                "秩/值区间只对停更前的样本成立，已自动排队精确归并补救"
            ),
        )
        result = approx.as_result(snap.snapshot_id)
        # 自动补救：精确任务跑在完整快照上
        self.submit_exact(q, snap.snapshot_id)
        return result

    def _approx_rebuild(self, snap: Snapshot, q: float) -> QuantileResult:
        """reject 路径：摄入期没有摘要，查询时从该快照自己的磁盘 run 重建。"""
        sketch = self._rebuild_sketch(snap)
        with self._lock:
            snap.sketch = sketch  # 缓存，后续查询复用
        value, r_lo, r_hi, v_lo, v_hi = sketch.query(q)
        target = max(1, math.ceil(q * snap.n))
        approx = ApproxResult(
            value=value,
            quantile=q,
            rank_lo=r_lo,
            rank_hi=r_hi,
            target_rank=target,
            n=snap.n,
            epsilon=sketch.epsilon,
            value_lo=v_lo,
            value_hi=v_hi,
            tuples_used=sketch.size,
            tuple_budget=self.tuple_budget,
            source=ResultSource.WIDENED,
            envelope_hard=sketch.envelope_is_hard(q),
            note=(
                "摄入被预算拒绝；已从本快照磁盘 run 重建摘要，"
                f"epsilon 放宽至 {sketch.epsilon:.4g}（放宽 {sketch.widen_count} 次）"
            ),
        )
        return approx.as_result(snap.snapshot_id)

    def _rebuild_sketch(self, snap: Snapshot) -> GKSummary:
        sketch = GKSummary(self.epsilon, self.tuple_budget)
        for v in disk.external_sorted_dump(snap.runs):
            while True:
                try:
                    sketch.insert(v)
                    break
                except BudgetExhausted as exc:
                    sketch.widen(exc.widened_epsilon)
        return sketch

    # ------------------------------------------------------------------ #
    # 精确路径：后台分批磁盘归并
    # ------------------------------------------------------------------ #
    def submit_exact(self, q: float, snapshot_id: Optional[int] = None) -> str:
        snap = self._resolve(snapshot_id)
        key = (snap.snapshot_id, q)
        with self._lock:
            existing = self._dedup.get(key)
            if existing is not None:
                return existing
            job_id = uuid.uuid4().hex[:12]
            job = _Job(
                progress=JobProgress(
                    job_id=job_id,
                    snapshot_id=snap.snapshot_id,
                    quantile=q,
                    status=JobStatus.PENDING,
                    total_runs=len(snap.runs),
                ),
                snapshot_id=snap.snapshot_id,
                quantile=q,
            )
            self._jobs[job_id] = job
            self._dedup[key] = job_id
        # pin 住快照：任务结束前 GC 不动它，新输入更不可能混进来
        self.store.pin(snap.snapshot_id)
        self._queue.put(job_id)
        return job_id

    def exact(self, q: float, snapshot_id: Optional[int] = None) -> QuantileResult:
        """同步精确查询（内部仍走磁盘归并，直接等结果）。"""
        job_id = self.submit_exact(q, snapshot_id)
        return self.wait(job_id)

    def refine(self, approximate_result: QuantileResult) -> str:
        """用户在一个近似结果上切换到精确精度。

        严格沿用原结果的 snapshot_id；快照没了就报 STALE_SNAPSHOT，
        绝不拿当前最新快照（可能已是新样本）补精度。
        """
        sid = approximate_result.snapshot_id
        if self.store.get(sid) is None:
            raise StaleSnapshotError(
                f"snapshot {sid} 已被回收，无法为旧结果补精度；请基于当前快照重新提交查询"
            )
        return self.submit_exact(approximate_result.quantile, sid)

    def wait(self, job_id: str, timeout: Optional[float] = None) -> QuantileResult:
        deadline = None if timeout is None else time.time() + timeout
        while True:
            with self._lock:
                job = self._jobs[job_id]
                if job.progress.status == JobStatus.DONE:
                    return job.result  # type: ignore[return-value]
                if job.progress.status == JobStatus.FAILED:
                    raise RuntimeError(job.progress.error)
            if deadline is not None and time.time() >= deadline:
                raise TimeoutError(job_id)
            time.sleep(0.01)

    def job_progress(self, job_id: str) -> JobProgress:
        with self._lock:
            return self._jobs[job_id].progress

    def jobs(self) -> List[JobProgress]:
        with self._lock:
            return [j.progress for j in self._jobs.values()]

    # ------------------------------------------------------------------ #
    def _worker_loop(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            with self._lock:
                job = self._jobs[job_id]
                job.progress.status = JobStatus.RUNNING
                snap = self.store.get(job.snapshot_id)
            try:
                assert snap is not None  # pin 保证存活
                target_rank = max(1, math.ceil(job.quantile * snap.n))

                def on_rank(rank: int, _sid=snap.snapshot_id, _jid=job_id, _n=snap.n,
                            _total=len(snap.runs), _target=target_rank) -> None:
                    # k 路归并按全局秩推进，折算成已归并的 run 比例
                    frac = min(1.0, rank / max(1, _target))
                    self._on_progress(_jid, min(_total, max(1, round(frac * _total))))

                value = disk.external_quantile(
                    snap.runs,
                    snap.n,
                    job.quantile,
                    progress_cb=on_rank,
                )
                approx = ApproxResult(
                    value=value,
                    quantile=job.quantile,
                    rank_lo=max(1, math.ceil(job.quantile * snap.n)),
                    rank_hi=max(1, math.ceil(job.quantile * snap.n)),
                    target_rank=max(1, math.ceil(job.quantile * snap.n)),
                    n=snap.n,
                    epsilon=0.0,
                    value_lo=value,
                    value_hi=value,
                    tuples_used=0,
                    tuple_budget=self.tuple_budget,
                    source=ResultSource.EXACT_DISK,
                    envelope_hard=True,
                )
                result = QuantileResult(
                    snapshot_id=snap.snapshot_id,
                    quantile=job.quantile,
                    value=value,
                    exact=True,
                    source=ResultSource.EXACT_DISK,
                    approx=approx,
                    exact_job_id=job_id,
                )
                with self._lock:
                    job.result = result
                    job.progress.status = JobStatus.DONE
                    job.progress.result = result
                    job.progress.runs_merged = job.progress.total_runs
            except Exception as exc:  # 任务失败不拖垮工作线程
                with self._lock:
                    job.progress.status = JobStatus.FAILED
                    job.progress.error = repr(exc)
            finally:
                self.store.release(job.snapshot_id)

    def _on_progress(self, job_id: str, runs_merged: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None:
                job.progress.runs_merged = min(
                    job.progress.total_runs,
                    max(job.progress.runs_merged, runs_merged),
                )

    # ------------------------------------------------------------------ #
    def _resolve(self, snapshot_id: Optional[int]) -> Snapshot:
        snap = (
            self.store.get(snapshot_id)
            if snapshot_id is not None
            else self.store.latest()
        )
        if snap is None:
            raise KeyError(f"snapshot {snapshot_id} not found")
        return snap

    def gc(self) -> List[int]:
        return self.store.gc()

    def shutdown(self) -> None:
        self._queue.put(None)
        self._worker.join(timeout=2)
