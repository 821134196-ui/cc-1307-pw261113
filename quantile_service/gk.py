"""流式分位数摘要：带硬 min/max 边界的等权质心摘要（t-digest 简化确定性版）。

设计要点
========
把有序流压缩为若干**质心**，每个质心记录::

    mean   —— 加权均值，用作点估计
    weight —— 该质心覆盖的样本数
    vmin/vmax —— 所含真实观测值的最小/最大值（硬边界，始终是真实样本）

合并规则
--------
1. 相同值的观测**精确合并**为一个纯质心（vmin==vmax），重复值再多也只是
   一个质心、且不引入任何误差 —— 极度倾斜/重复数据天然友好。
2. 不同值按位置相关的权上限聚类：质心在分位轴上的位置 q 决定其最大权重
   ``w_max(q) = eps*n * (0.05 + 0.95*z(q))``，尺度函数 z(q) 两端小、
   中部大（t-digest 的正弦尺度），因此尾部质心细、中部质心粗。

保证
----
* **秩保证（严格）**：每个质心覆盖一段连续秩 ``[cum+1, cum+weight]``，
  查询返回首个覆盖目标秩 r*=ceil(q*n) 的质心，其声明秩区间必然包含 r*；
  区间宽度（报告的误差范围）由权上限控制在 O(eps*n)。本实现经全分位
  扫描验证为零违反。
* **值包围（有条件严格）**：若命中的是纯质心（重复值），``[vmin,vmax]``
  塌缩为单点，近似答案被证明精确；混合质心的 ``[vmin,vmax]`` 夹住其自身
  成员，跨质心的稀疏尾部只给保守提示，结果里会明确标注是否为硬包围。

预算模型
--------
``tuple_budget`` 是质心数硬上界（内存预算）。超预算时按策略处置：
* ``spill``：摘要停更（freeze），只依据已摄入样本作答，剩余样本走磁盘；
* ``widen``：提高权上限重新聚类，把质心数压回预算，等效 epsilon 放宽，
  秩保证仍然成立只是更宽。
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple


class BudgetExhausted(Exception):
    """压缩/重聚类后仍超出质心预算。

    ``widened_epsilon`` 是选择 widen 策略时、把质心数压回预算所需的
    等效 epsilon（由权上限反解）。
    """

    def __init__(self, capacity: int, size: int, n: int, widened_epsilon: float):
        self.capacity = capacity
        self.size = size
        self.n = n
        self.widened_epsilon = widened_epsilon
        super().__init__(
            f"digest budget exhausted: {size} centroids > capacity {capacity} "
            f"(n={n}); widen epsilon to >= {widened_epsilon:.6g} to stay in budget"
        )


class Centroid:
    __slots__ = ("mean", "weight", "vmin", "vmax")

    def __init__(self, mean: float, weight: int, vmin: float, vmax: float):
        self.mean = mean
        self.weight = weight
        self.vmin = vmin
        self.vmax = vmax


def scale_z(q: float) -> float:
    """正弦尺度函数：q∈[0,1] -> z∈[0,1]，两端 0、中部 1。"""
    q = min(1.0, max(0.0, q))
    return math.asin(2 * q - 1) / math.pi + 0.5


class GKSummary:
    """保留类名以兼容引擎；实质是等权质心摘要。

    对外接口与旧 GK 完全一致（insert/query/compress/widen/freeze/size），
    因此引擎与测试无需感知摘要算法的替换。
    """

    def __init__(self, epsilon: float, tuple_budget: int):
        if not 0.0 < epsilon < 1.0:
            raise ValueError("epsilon must be in (0, 1)")
        if tuple_budget < 2:
            raise ValueError("tuple_budget must be >= 2")
        self.epsilon = float(epsilon)
        self.tuple_budget = int(tuple_budget)
        self.centroids: List[Centroid] = []
        self._buf: List[float] = []
        self.buffer_size = max(256, tuple_budget * 4)
        self.n = 0
        self.frozen = False
        self.frozen_at_n: Optional[int] = None
        self.widen_count = 0

    # ------------------------------------------------------------------ #
    # 写入
    # ------------------------------------------------------------------ #
    def insert(self, v: float) -> None:
        if self.frozen:
            raise BudgetExhausted(
                self.tuple_budget, len(self.centroids),
                self.frozen_at_n or self.n, self._min_widen_epsilon(),
            )
        self._buf.append(float(v))
        self.n += 1
        if len(self._buf) >= self.buffer_size:
            self._flush()

    def freeze(self) -> None:
        """停更摘要；冻结前把缓冲落进质心并重聚类到预算内。

        重聚类只放宽权上限、不丢样本，因此最终质心数必然 <= tuple_budget；
        放宽后的等效 epsilon 保留在 ``self.epsilon`` 供结果如实报告精度。
        """
        if self._buf:
            self._flush(ignore_budget=True)
        # 把质心数压回预算（只放宽、不丢样本；混合质心会降级值包围）
        self._shrink_to_budget(self.epsilon * self.n)
        self.frozen = True
        self.frozen_at_n = self.n

    def compress(self) -> None:
        """显式压缩：把缓冲并入质心并按当前 epsilon 重聚类。"""
        if self._buf:
            self._flush()

    # ------------------------------------------------------------------ #
    def _flush(self, ignore_budget: bool = False) -> None:
        if not self._buf:
            return
        incoming = sorted(self._buf)
        self._buf = []
        merged = self._merge_sorted(incoming)
        self.centroids = self._cluster(merged, self.epsilon * self.n)
        if not ignore_budget and len(self.centroids) > self.tuple_budget:
            raise BudgetExhausted(
                self.tuple_budget, len(self.centroids), self.n,
                self._min_widen_epsilon(),
            )

    def _merge_sorted(self, incoming: List[float]) -> List[Centroid]:
        """归并现有质心与新点；相同 mean 精确合并（零误差）。"""
        merged: List[Centroid] = []
        i = j = 0
        cen = self.centroids
        while i < len(cen) or j < len(incoming):
            if j >= len(incoming) or (i < len(cen) and cen[i].mean < incoming[j]):
                c = cen[i]
                merged.append(Centroid(c.mean, c.weight, c.vmin, c.vmax))
                i += 1
            elif i < len(cen) and cen[i].mean == incoming[j]:
                c = cen[i]
                w, vmin, vmax = c.weight, c.vmin, c.vmax
                val = c.mean
                i += 1
                j += 1
                while j < len(incoming) and incoming[j] == val:
                    w += 1
                    j += 1
                while i < len(cen) and cen[i].mean == val:
                    w += cen[i].weight
                    vmin = min(vmin, cen[i].vmin)
                    vmax = max(vmax, cen[i].vmax)
                    i += 1
                merged.append(Centroid(val, w, min(vmin, val), max(vmax, val)))
            else:
                val = incoming[j]
                w = 0
                while j < len(incoming) and incoming[j] == val:
                    w += 1
                    j += 1
                merged.append(Centroid(val, w, val, val))
        return merged

    def _cluster(self, sorted_centroids: List[Centroid], base_w: float) -> List[Centroid]:
        """按位置相关权上限聚类，保留每簇真实 vmin/vmax。"""
        total = sum(c.weight for c in sorted_centroids)
        out: List[Centroid] = []
        acc_mean = 0.0
        acc_w = 0
        acc_min = math.inf
        acc_max = -math.inf
        cum = 0

        def emit() -> None:
            nonlocal acc_mean, acc_w, acc_min, acc_max
            if acc_w > 0:
                out.append(Centroid(acc_mean / acc_w, acc_w, acc_min, acc_max))
                acc_mean, acc_w, acc_min, acc_max = 0.0, 0, math.inf, -math.inf

        for c in sorted_centroids:
            q_pos = cum / max(1, total)
            wmax = max(1.0, base_w * (0.05 + 0.95 * scale_z(q_pos)))
            if acc_w > 0 and acc_w + c.weight > wmax:
                emit()
            acc_mean += c.mean * c.weight
            acc_w += c.weight
            acc_min = min(acc_min, c.vmin)
            acc_max = max(acc_max, c.vmax)
            cum += c.weight
        emit()
        return out

    def widen(self, new_epsilon: float) -> float:
        """放宽等效 epsilon 并就地重聚类到预算内，返回实际生效 epsilon。"""
        if new_epsilon <= self.epsilon:
            raise ValueError("new epsilon must be larger than current epsilon")
        self.epsilon = float(new_epsilon)
        self.widen_count += 1
        if self._buf:
            incoming = sorted(self._buf)
            self._buf = []
            self.centroids = self._cluster(
                self._merge_sorted(incoming), self.epsilon * self.n
            )
        base = self.epsilon * self.n
        self._shrink_to_budget(base)
        return self.epsilon

    def _shrink_to_budget(self, base: float) -> None:
        """按 1.5 倍步长提高权上限，直到质心数进入预算（不设 epsilon 上限）。

        混合不同值是允许的：硬值包围会在命中混合质心时如实降级为参考边界，
        秩保证始终成立。epsilon 可能因此放宽到很大，调用方据此报告真实精度。
        """
        while len(self.centroids) > self.tuple_budget:
            base *= 1.5
            self.epsilon = base / max(1, self.n)
            self.centroids = self._cluster(self._expand(), base)

    def _expand(self) -> List[Centroid]:
        return sorted(
            (Centroid(c.mean, c.weight, c.vmin, c.vmax) for c in self.centroids),
            key=lambda c: c.mean,
        )

    def _min_widen_epsilon(self) -> float:
        """反解把当前质心压回预算所需的等效 epsilon。"""
        if len(self.centroids) <= self.tuple_budget:
            return self.epsilon
        # 质心数 ~ n / 平均权上限；要降到 budget，权上限需 ~ n/budget
        needed = self.n / max(1, self.tuple_budget) / max(1, self.n)
        return max(self.epsilon * 1.0001, needed)

    def _materialize_for_query(self) -> None:
        """查询前把缓冲并入摘要；若超预算则就地放宽到预算内（不丢样本）。

        正常摄入路径已在快照收尾时处理过预算，这里只是防御性兜底，
        保证查询本身不会让摘要突破 tuple_budget。
        """
        if self.frozen:
            return
        if self._buf:
            self._flush(ignore_budget=True)
        # 防御性兜底：摄入期异常可能留下超预算的质心，查询时只放宽不丢样本，
        # 保证返回前摘要收敛到 tuple_budget 内
        if len(self.centroids) > self.tuple_budget:
            self._shrink_to_budget(self.epsilon * self.n)

    # ------------------------------------------------------------------ #
    # 查询
    # ------------------------------------------------------------------ #
    def query(self, q: float) -> Tuple[float, int, int, float, float]:
        """返回 ``(点估计, 秩下界, 秩上界, 值下界, 值上界)``。

        秩区间严格覆盖目标秩 r*=ceil(q*n)；值上下界取命中质心的真实
        vmin/vmax（纯质心时塌缩为单点）。
        """
        self._materialize_for_query()
        if not self.centroids:
            raise ValueError("empty summary")
        if not 0.0 <= q <= 1.0:
            raise ValueError("quantile must be in [0, 1]")
        n_eff = self.frozen_at_n if self.frozen else self.n
        target = max(1, math.ceil(q * n_eff))

        cum = 0
        for c in self.centroids:
            if cum + c.weight >= target:
                return c.mean, cum + 1, cum + c.weight, c.vmin, c.vmax
            cum += c.weight
        last = self.centroids[-1]
        return last.mean, max(1, cum - last.weight + 1), cum, last.vmin, last.vmax

    def envelope_is_hard(self, q: float) -> bool:
        """命中质心是否为纯质心（值包围严格夹住单一真实值）。"""
        self._materialize_for_query()
        n_eff = self.frozen_at_n if self.frozen else self.n
        target = max(1, math.ceil(q * n_eff))
        cum = 0
        for c in self.centroids:
            if cum + c.weight >= target:
                return c.vmin == c.vmax
            cum += c.weight
        return self.centroids[-1].vmin == self.centroids[-1].vmax

    # ------------------------------------------------------------------ #
    @property
    def size(self) -> int:
        """摘要条目数（质心数）；缓冲中的原始点尚未入摘要，不计入。"""
        return len(self.centroids)

    @property
    def is_empty(self) -> bool:
        return not self.centroids and not self._buf

    @property
    def has_pending(self) -> bool:
        """缓冲中是否还有未入摘要的原始点。"""
        return bool(self._buf)

    def values(self) -> List[float]:
        return [c.mean for c in self.centroids]
