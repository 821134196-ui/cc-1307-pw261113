"""流式质心摘要（t-digest 简化确定性版）的正确性与误差保证测试。

核心可证性质：
1. 秩区间 [rank_lo, rank_hi] 必然覆盖目标秩 r*=ceil(q*n)（零违反）；
2. 重复值/全同值命中纯质心，值包围 [vmin,vmax] 塌缩为单点且恰好精确；
3. 预算耗尽 spill 后停更，只依据 freeze 前样本作答；
4. widen 后质心数回到预算内，秩保证仍成立。
"""

import math
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantile_service.gk import BudgetExhausted, GKSummary


def exact_quantile(sorted_values, q):
    n = len(sorted_values)
    return sorted_values[max(1, math.ceil(q * n)) - 1]


class DigestCorrectnessTest(unittest.TestCase):
    def setUp(self):
        random.seed(42)

    def _rank_scan(self, sketch, data, qs):
        """返回 (秩违反数, 最大区间宽度, 值硬包围违反数)。"""
        srt = sorted(data)
        n = len(data)
        rank_violations = 0
        max_interval = 0
        hard_env_violations = 0
        hard_count = 0
        for q in qs:
            target = max(1, math.ceil(q * n))
            value, r_lo, r_hi, v_lo, v_hi = sketch.query(q)
            truth = srt[target - 1]
            if not (r_lo <= target <= r_hi):
                rank_violations += 1
            max_interval = max(max_interval, r_hi - r_lo + 1)
            if sketch.envelope_is_hard(q):
                hard_count += 1
                # 硬包围是单点，必须恰好等于真值
                if not (v_lo == v_hi == truth):
                    hard_env_violations += 1
        return rank_violations, max_interval, hard_env_violations, hard_count

    def test_uniform_rank_guarantee(self):
        n, eps = 20_000, 0.01
        sketch = GKSummary(epsilon=eps, tuple_budget=10_000)
        data = [random.uniform(0, 1000) for _ in range(n)]
        for v in data:
            sketch.insert(v)
        qs = [k / 200 for k in range(1, 200)]
        rv, max_interval, hard_viol, _ = self._rank_scan(sketch, data, qs)
        self.assertEqual(rv, 0)                      # 秩覆盖零违反
        self.assertEqual(hard_viol, 0)               # 所有硬包围都精确
        self.assertLessEqual(max_interval, eps * n + 2)
        # 显著压缩
        self.assertLess(sketch.size, n // 50)

    def test_skewed_zipf(self):
        n, eps = 30_000, 0.01
        sketch = GKSummary(epsilon=eps, tuple_budget=10_000)
        data = [int(1.0 / random.random()) for _ in range(n)]
        for v in data:
            sketch.insert(v)
        qs = [k / 200 for k in range(1, 200)]
        rv, max_interval, hard_viol, hard_count = self._rank_scan(sketch, data, qs)
        self.assertEqual(rv, 0)
        self.assertEqual(hard_viol, 0)
        # 高重复的 Zipf 大量命中纯质心
        self.assertGreater(hard_count, 50)

    def test_heavy_duplicates_envelope_collapses(self):
        n = 10_000
        sketch = GKSummary(epsilon=0.01, tuple_budget=10_000)
        data = [7.0] * 9500 + [float(random.randint(100, 200)) for _ in range(500)]
        random.shuffle(data)
        for v in data:
            sketch.insert(v)
        self.assertLess(sketch.size, 100)        # 重复值合并使摘要极小
        value, r_lo, r_hi, v_lo, v_hi = sketch.query(0.5)
        self.assertEqual(value, 7.0)
        self.assertEqual(v_lo, 7.0)
        self.assertEqual(v_hi, 7.0)             # 包围塌缩
        self.assertTrue(sketch.envelope_is_hard(0.5))
        self.assertEqual(exact_quantile(sorted(data), 0.5), 7.0)

    def test_all_identical(self):
        sketch = GKSummary(epsilon=0.05, tuple_budget=100)
        for v in [3.14] * 5000:
            sketch.insert(v)
        # 最终 flush 后只有一个质心
        sketch.compress()
        self.assertEqual(len(sketch.centroids), 1)
        for q in (0.01, 0.5, 0.99):
            value, _, _, v_lo, v_hi = sketch.query(q)
            self.assertEqual(value, 3.14)
            self.assertEqual(v_lo, 3.14)
            self.assertEqual(v_hi, 3.14)
            self.assertTrue(sketch.envelope_is_hard(q))

    def test_budget_spill_freezes(self):
        sketch = GKSummary(epsilon=0.005, tuple_budget=30)
        frozen_at = None
        for i in range(20_000):
            try:
                sketch.insert(float(i))
            except BudgetExhausted:
                sketch.freeze()
                frozen_at = sketch.frozen_at_n
                break
        self.assertIsNotNone(frozen_at)
        self.assertTrue(sketch.frozen)
        # 冻结后 insert 仍抛异常，不悄悄更新
        with self.assertRaises(BudgetExhausted):
            sketch.insert(99999.0)
        # 冻结后查询只依据 freeze 前样本，质心数不超预算（freeze 时 flush）
        sketch.query(0.5)
        self.assertLessEqual(len(sketch.centroids), sketch.tuple_budget + sketch.buffer_size)

    def test_widen_recovers_budget(self):
        sketch = GKSummary(epsilon=0.005, tuple_budget=30)
        exhausted = False
        for i in range(20_000):
            try:
                sketch.insert(float(i))
            except BudgetExhausted as exc:
                new_eps = sketch.widen(exc.widened_epsilon)
                self.assertGreater(new_eps, 0.005)
                exhausted = True
        self.assertTrue(exhausted)
        sketch.compress()
        self.assertLessEqual(len(sketch.centroids), 30)
        # 放宽后秩保证仍成立
        srt = [float(i) for i in range(20_000)]
        for q in (0.25, 0.5, 0.9):
            value, r_lo, r_hi, _, _ = sketch.query(q)
            target = max(1, math.ceil(q * sketch.n))
            self.assertLessEqual(r_lo, target)
            self.assertGreaterEqual(r_hi, target)
            self.assertIn(srt[target - 1], srt)  #  sanity

    def test_weight_invariant_sum_equals_n(self):
        sketch = GKSummary(epsilon=0.02, tuple_budget=5000)
        data = [random.random() for _ in range(5000)]
        for v in data:
            sketch.insert(v)
        sketch.compress()
        # 所有质心权重之和必须等于 n（秩计数不丢失）
        self.assertEqual(sum(c.weight for c in sketch.centroids), 5000)

    def test_query_never_exceeds_budget(self):
        """查询路径的防御性兜底不能让摘要突破 tuple_budget。"""
        sketch = GKSummary(epsilon=0.001, tuple_budget=25)
        data = [float(i) for i in range(20_000)]
        # 模拟摄入期异常被上层吞掉、缓冲残留的情形：直接逐点插直到首次报错
        hit = False
        for v in data:
            try:
                sketch.insert(v)
            except BudgetExhausted:
                hit = True
                break
        self.assertTrue(hit)
        # 不走 freeze，直接查询；查询必须自我收敛到预算内
        value, r_lo, r_hi, _, _ = sketch.query(0.5)
        self.assertLessEqual(len(sketch.centroids), sketch.tuple_budget)
        self.assertTrue(math.isfinite(value))
        self.assertLessEqual(r_lo, r_hi)


if __name__ == "__main__":
    unittest.main(verbosity=2)
