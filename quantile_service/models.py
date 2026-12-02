"""服务对外暴露的数据结构与枚举。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class ResultSource(str, Enum):
    """结果来源 —— 让用户知道手里的数字是怎么来的。"""

    APPROX = "approx"          # 直接来自 GK 摘要，预算内，误差有正式保证
    APPROX_DEGRADED = "approx_degraded"  # 预算耗尽且策略为 spill：摘要停更，保证失效
    WIDENED = "approx_widened"  # 预算耗尽后放宽 epsilon 重建，仍有保证但更宽
    EXACT_DISK = "exact_disk"  # 分批磁盘归并算出的精确值


class JobStatus(str, Enum):
    """精确计算后台任务状态。"""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class ApproxResult:
    """一次近似查询的完整答复，误差范围是一等公民。"""

    value: float
    quantile: float
    # 秩保证：真实分位点的最近秩 r*=ceil(q*n) 一定落在 [rank_lo, rank_hi]
    rank_lo: int
    rank_hi: int
    target_rank: int
    n: int
    epsilon: float
    # 值包围：摘要里两个真实观测值构成的硬区间，真实答案必在其中
    value_lo: float
    value_hi: float
    # 摘要实际占用的元组数（预算消耗）
    tuples_used: int
    tuple_budget: int
    source: ResultSource
    # 值包围是否为硬保证（命中纯质心=重复值，[lo,hi] 夹住单一真实值）
    envelope_hard: bool = True
    # degrade / widen 时给一句人话解释
    note: str = ""
    computed_at: float = field(default_factory=time.time)

    @property
    def rank_error_bound(self) -> int:
        """保证的最大秩偏差（|估计秩 - 真实秩| <= 该值）。"""
        return self.rank_hi - self.target_rank

    @property
    def value_is_exact(self) -> bool:
        """值包围塌缩为单点 —— 重复值数据上常见，近似恰好等于精确。"""
        return self.value_lo == self.value_hi

    def as_result(self, snapshot_id: int) -> "QuantileResult":
        return QuantileResult(
            snapshot_id=snapshot_id,
            quantile=self.quantile,
            value=self.value,
            exact=False,
            source=self.source,
            approx=self,
        )


@dataclass
class QuantileResult:
    """统一结果信封：精确与近似共用，附带快照血缘。"""

    snapshot_id: int
    quantile: float
    value: float
    exact: bool
    source: ResultSource
    approx: Optional[ApproxResult] = None
    exact_job_id: Optional[str] = None
    computed_at: float = field(default_factory=time.time)


@dataclass
class JobProgress:
    """后台精确任务的进度视图。"""

    job_id: str
    snapshot_id: int
    quantile: float
    status: JobStatus
    runs_merged: int = 0
    total_runs: int = 0
    result: Optional[QuantileResult] = None
    error: Optional[str] = None

    @property
    def fraction(self) -> float:
        if self.status == JobStatus.DONE:
            return 1.0
        if self.total_runs <= 0:
            return 0.0
        return self.runs_merged / self.total_runs
