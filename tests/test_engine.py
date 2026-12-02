"""磁盘外部归并与服务引擎测试（含快照并发隔离）。"""

import math
import os
import random
import shutil
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantile_service import disk
from quantile_service.engine import (
    BudgetPolicy,
    QuantileService,
    StaleSnapshotError,
)
from quantile_service.models import JobStatus, ResultSource


def exact_quantile(values, q):
    srt = sorted(values)
    return srt[max(1, math.ceil(q * len(srt))) - 1]


class DiskMergeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qdisk_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_external_quantile_matches_in_memory(self):
        random.seed(7)
        data = [random.randint(0, 10_000) for _ in range(25_000)]
        runs = disk.spill_runs(iter(data), self.tmp, batch_size=977)
        # 故意选不整除的批大小，制造多个不等长 run
        self.assertGreater(len(runs), 5)
        self.assertEqual(sum(r.count for r in runs), len(data))

        dumped = disk.external_sorted_dump(runs)
        self.assertEqual(dumped, sorted(data))

        for q in (0.0, 0.01, 0.33, 0.5, 0.9, 0.999, 1.0):
            got = disk.external_quantile(runs, len(data), q)
            self.assertEqual(got, exact_quantile(data, q), f"q={q}")

    def test_progress_callback_fires(self):
        data = list(range(10_000))
        random.shuffle(data)
        runs = disk.spill_runs(iter(data), self.tmp, batch_size=500)
        seen = []
        disk.external_quantile(runs, len(data), 0.75, progress_cb=seen.append)
        self.assertTrue(seen)
        self.assertEqual(seen[-1], math.ceil(0.75 * 10_000))


class EngineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qengine_")
        random.seed(11)

    def tearDown(self):
        if hasattr(self, "svc"):
            self.svc.shutdown()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _make_service(self, **kw):
        self.svc = QuantileService(workroot=self.tmp, **kw)
        return self.svc

    def test_approx_then_exact_same_snapshot(self):
        svc = self._make_service(epsilon=0.02, tuple_budget=5000, batch_size=2000)
        data = [random.expovariate(1 / 100) for _ in range(20_000)]
        snap = svc.load(data, label="exp")

        r_approx = svc.approximate(0.9)
        self.assertEqual(r_approx.snapshot_id, snap.snapshot_id)
        self.assertFalse(r_approx.exact)
        self.assertEqual(r_approx.source, ResultSource.APPROX)
        self.assertIsNotNone(r_approx.approx)
        self.assertGreaterEqual(r_approx.approx.rank_hi, r_approx.approx.target_rank)

        r_exact = svc.exact(0.9)
        self.assertTrue(r_exact.exact)
        self.assertEqual(r_exact.source, ResultSource.EXACT_DISK)
        self.assertEqual(r_exact.snapshot_id, snap.snapshot_id)
        self.assertAlmostEqual(r_exact.value, exact_quantile(data, 0.9))

        # 秩保证：目标秩必须落在声明的秩区间内
        a = r_approx.approx
        self.assertLessEqual(a.rank_lo, a.target_rank)
        self.assertGreaterEqual(a.rank_hi, a.target_rank)
        # 硬值包围（命中纯质心）时，精确答案必须恰好落在包围内
        if a.envelope_hard:
            self.assertLessEqual(a.value_lo, r_exact.value + 1e-9)
            self.assertGreaterEqual(a.value_hi, r_exact.value - 1e-9)

    def test_snapshot_change_does_not_pollute_inflight_exact(self):
        """核心并发不变量：输入换了快照，在途精确任务仍只算旧样本。"""
        svc = self._make_service(epsilon=0.05, tuple_budget=2000, batch_size=1000)
        old_data = [1.0] * 8000
        snap_old = svc.load(old_data, label="v1")

        # 提交旧快照的精确任务，但先不让它快速跑完 —— 用极小批制造多 run
        job_id = svc.submit_exact(0.5, snap_old.snapshot_id)

        # 并发地载入完全不同的新快照（值域完全不同）
        new_data = [999.0] * 6000
        snap_new = svc.load(new_data, label="v2")
        self.assertNotEqual(snap_old.snapshot_id, snap_new.snapshot_id)

        result = svc.wait(job_id)
        self.assertEqual(result.snapshot_id, snap_old.snapshot_id)
        self.assertEqual(result.value, 1.0)  # 绝不可能出现 999

        # 新快照上的查询是独立血缘
        r_new = svc.exact(0.5, snap_new.snapshot_id)
        self.assertEqual(r_new.value, 999.0)
        self.assertEqual(r_new.snapshot_id, snap_new.snapshot_id)

    def test_refuse_to_refine_with_new_snapshot(self):
        """精度切换绑定旧 snapshot_id；旧快照被 GC 后明确报错而非混用数据。"""
        svc = self._make_service(epsilon=0.05, tuple_budget=2000, batch_size=1000)
        snap_old = svc.load([1.0] * 3000, label="v1")
        old_approx = svc.approximate(0.5, snap_old.snapshot_id)

        svc.load([999.0] * 3000, label="v2")
        collected = svc.gc()  # 旧快照无引用且非最新 -> 被回收
        self.assertIn(snap_old.snapshot_id, collected)

        with self.assertRaises(StaleSnapshotError):
            svc.refine(old_approx)

    def test_refine_uses_pinned_snapshot_even_after_new_load(self):
        # 小 batch 制造大量 run，让精确任务在检查 pin 时仍在途
        svc = self._make_service(epsilon=0.05, tuple_budget=2000, batch_size=128)
        snap_old = svc.load([5.0] * 4000, label="v1")
        old_approx = svc.approximate(0.5, snap_old.snapshot_id)

        job_id = svc.refine(old_approx)  # pin 住旧快照
        svc.load([500.0] * 4000, label="v2")

        # 若任务仍在途，GC 动不了被 pin 的快照；若已完成则直接验证结果血缘
        progress = svc.job_progress(job_id)
        if progress.status != JobStatus.DONE:
            self.assertEqual(svc.gc(), [])

        result = svc.wait(job_id)
        self.assertEqual(result.value, 5.0)
        self.assertEqual(result.snapshot_id, snap_old.snapshot_id)
        # 任务结束释放后，旧快照可被回收
        self.assertIn(snap_old.snapshot_id, svc.gc())

    def test_spill_policy_degrades_and_auto_remediates(self):
        svc = self._make_service(
            epsilon=0.0005, tuple_budget=30, batch_size=2000,
            budget_policy=BudgetPolicy.SPILL,
        )
        data = [float(i) for i in range(30_000)]  # 高基数，必爆预算
        snap = svc.load(data)
        self.assertTrue(snap.sketch_degraded)
        self.assertTrue(snap.sketch.frozen)
        self.assertLess(snap.frozen_n, snap.n)

        r = svc.approximate(0.5)
        self.assertEqual(r.source, ResultSource.APPROX_DEGRADED)
        self.assertIn("停更", r.approx.note)
        # 自动排队了精确补救任务
        jobs = [j for j in svc.jobs()
                if j.snapshot_id == snap.snapshot_id and j.quantile == 0.5]
        self.assertEqual(len(jobs), 1)
        exact_r = svc.wait(jobs[0].job_id)
        self.assertTrue(exact_r.exact)
        self.assertEqual(exact_r.value, exact_quantile(data, 0.5))

    def test_widen_policy_keeps_guarantee_with_wider_epsilon(self):
        svc = self._make_service(
            epsilon=0.0005, tuple_budget=30, batch_size=2000,
            budget_policy=BudgetPolicy.WIDEN,
        )
        data = [float(i) for i in range(30_000)]
        snap = svc.load(data)
        self.assertFalse(snap.sketch.frozen)
        self.assertGreater(snap.sketch.epsilon, 0.0005)
        self.assertLessEqual(snap.sketch.size, 30)

        r = svc.approximate(0.9)
        self.assertEqual(r.source, ResultSource.APPROX)
        self.assertEqual(r.approx.epsilon, snap.sketch.epsilon)
        # 放宽后秩保证仍成立：目标秩落在声明区间内
        self.assertLessEqual(r.approx.rank_lo, r.approx.target_rank)
        self.assertGreaterEqual(r.approx.rank_hi, r.approx.target_rank)

    def test_reject_policy_rebuilds_from_disk(self):
        svc = self._make_service(
            epsilon=0.001, tuple_budget=30, batch_size=2000,
            budget_policy=BudgetPolicy.REJECT,
        )
        data = [float(i) for i in range(20_000)]
        snap = svc.load(data)
        self.assertIsNone(snap.sketch)  # 摄入期完全没建摘要

        r = svc.approximate(0.75)
        self.assertEqual(r.source, ResultSource.WIDENED)
        self.assertIsNotNone(snap.sketch)  # 查询后重建并缓存
        # 重建摘要的秩保证成立
        self.assertLessEqual(r.approx.rank_lo, r.approx.target_rank)
        self.assertGreaterEqual(r.approx.rank_hi, r.approx.target_rank)

    def test_duplicates_approx_is_provably_exact(self):
        svc = self._make_service(epsilon=0.05, tuple_budget=500, batch_size=1000)
        data = [42.0] * 9000 + [float(i) for i in range(1000)]
        random.shuffle(data)
        snap = svc.load(data)
        r = svc.approximate(0.5)
        self.assertTrue(r.approx.value_is_exact)
        self.assertEqual(r.value, 42.0)
        self.assertEqual(r.value, exact_quantile(data, 0.5))

    def test_job_dedup_and_progress(self):
        svc = self._make_service(epsilon=0.05, tuple_budget=1000, batch_size=700)
        svc.load([random.random() for _ in range(10_000)])
        j1 = svc.submit_exact(0.5)
        j2 = svc.submit_exact(0.5)
        self.assertEqual(j1, j2)  # 同快照同分位去重
        result = svc.wait(j1)
        self.assertEqual(svc.job_progress(j1).status, JobStatus.DONE)
        self.assertEqual(svc.job_progress(j1).fraction, 1.0)
        self.assertTrue(result.exact)

    def test_concurrent_queries_thread_safety(self):
        svc = self._make_service(epsilon=0.02, tuple_budget=3000, batch_size=1500)
        data = [random.gauss(50, 10) for _ in range(30_000)]
        svc.load(data)
        errors = []

        def worker(qs):
            try:
                for q in qs:
                    a = svc.approximate(q)
                    e = svc.exact(q)
                    # 秩保证始终成立；硬包围时精确值还须落在值包围内
                    assert a.approx.rank_lo <= a.approx.target_rank <= a.approx.rank_hi
                    if a.approx.envelope_hard:
                        assert a.approx.value_lo <= e.value <= a.approx.value_hi
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [
            threading.Thread(target=worker, args=([0.25, 0.5, 0.75, 0.9],))
            for _ in range(4)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
