"""交互式分位数计算服务。

同一份输入快照上同时支持：
* 精确分位数（分批磁盘归并，外部排序）
* 近似分位数（流式质心摘要，带可证明的秩误差范围）

并发安全的核心手段是不可变快照：任何结果（及其后续补精度）都永久绑定
创建请求时的快照编号，输入更新只会产生新快照，旧结果永远不会混入新样本。
"""

from .engine import BudgetPolicy, QuantileService, StaleSnapshotError
from .gk import BudgetExhausted, GKSummary
from .models import (
    ApproxResult,
    JobStatus,
    QuantileResult,
    ResultSource,
)
from .snapshot import Snapshot

__all__ = [
    "ApproxResult",
    "BudgetExhausted",
    "BudgetPolicy",
    "GKSummary",
    "JobStatus",
    "QuantileResult",
    "QuantileService",
    "ResultSource",
    "Snapshot",
    "StaleSnapshotError",
]
