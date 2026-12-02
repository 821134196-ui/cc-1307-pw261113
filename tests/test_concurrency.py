"""并发压力测试：高频快照切换与精度切换交错，验证血缘不变量。"""

import math
import os
import random
import shutil
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantile_service.engine import BudgetPolicy, QuantileService
from quantile_service.models import JobStatus


class ConcurrencyStressTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="qstress_")
        self.svc = QuantileService(
            self.tmp, epsilon=0.03, tuple_budget=1500, batch_size=700,
            budget_policy=BudgetPolicy.SPILL,
        )

    def tearDown(self):
        self.svc.shutdown()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_interleaved_snapshot_switch_and_refine(self):
        """载入多个值域互不相交的快照，对每个快照提交精确任务，
        所有结果必须严格等于该快照自己的常量值。"""
        constants = [1.0, 100.0, 999.0, -50.0, 42.0]
        submitted = []  # (job_id, expected_value, snapshot_id)
        for idx, c in enumerate(constants):
            snap = self.svc.load([c] * 5000, label=f"const-{c}")
            approx = self.svc.approximate(0.7, snap.snapshot_id)
            job_id = self.svc.submit_exact(0.7, snap.snapshot_id)
            submitted.append((job_id, c, snap.snapshot_id))
            # 近似结果也必须属于当前快照
            self.assertEqual(approx.snapshot_id, snap.snapshot_id)

        errors = []
        for job_id, expected, sid in submitted:
            result = self.svc.wait(job_id)
            if result.value != expected or result.snapshot_id != sid:
                errors.append((job_id, expected, result.value, sid, result.snapshot_id))
        self.assertEqual(errors, [], f"血缘污染: {errors}")

    def test_parallel_loaders_and_queryers(self):
        """一个线程持续制造新快照，多个线程在各自快照上查询，结果不串。"""
        barrier = threading.Barrier(5)
        failures = []

        def loader():
            barrier.wait()
            for round_ in range(8):
                c = float(round_ * 1000 + 7)
                self.svc.load([c] * 3000, label=f"loader-{round_}")

        def queryer(seed):
            rnd = random.Random(seed)
            barrier.wait()
            for _ in range(20):
                snap = self.svc.latest_snapshot()
                if snap is None:
                    continue
                sid = snap.snapshot_id
                q = rnd.choice((0.25, 0.5, 0.9))
                try:
                    a = self.svc.approximate(q, sid)
                    # 结果血缘必须就是查询时指定的快照
                    if a.snapshot_id != sid:
                        failures.append(("wrong-snapshot", sid, a.snapshot_id))
                    # 秩保证
                    ap = a.approx
                    if not (ap.rank_lo <= ap.target_rank <= ap.rank_hi):
                        failures.append(("rank", sid, q))
                except KeyError:
                    # 快照可能在查询瞬间被并发逻辑回收（本测试不调 gc，
                    # 仅防御性处理）
                    pass

        threads = [threading.Thread(target=loader)]
        threads += [threading.Thread(target=queryer, args=(s,)) for s in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=60)
        self.assertEqual(failures, [])

    def test_disk_runs_actually_persisted(self):
        """分批磁盘归并的 run 文件必须真实存在且计数完整。"""
        snap = self.svc.load([float(i) for i in range(10_000)])
        self.assertGreater(len(snap.runs), 1)
        total = 0
        for run in snap.runs:
            self.assertTrue(os.path.exists(run.path))
            with open(run.path, encoding="ascii") as fh:
                lines = [float(x) for x in fh.read().split()]
            # 每个 run 内部有序
            self.assertEqual(lines, sorted(lines))
            total += len(lines)
        self.assertEqual(total, snap.n)

    def test_all_jobs_terminal_state(self):
        self.svc.load([random.random() for _ in range(5000)])
        ids = [self.svc.submit_exact(q) for q in (0.1, 0.5, 0.9)]
        for jid in ids:
            self.svc.wait(jid)
        for jid in ids:
            self.assertEqual(self.svc.job_progress(jid).status, JobStatus.DONE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
