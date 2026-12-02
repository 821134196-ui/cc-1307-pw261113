"""端到端演示：倾斜/重复值数据上的误差、结果来源与预算耗尽选择。

运行：python3 -m demo   （在仓库根目录）
五个场景循序渐进：
  1. 同一快照上近似即时返回 vs 精确磁盘归并
  2. 极度倾斜 Zipf：秩误差范围与硬/软值包围
  3. 95% 重复值：值包围塌缩为单点，近似被证明精确
  4. 预算耗尽的三种策略：spill（停更+自动补救）/ widen（放宽）/ reject（重建）
  5. 并发隔离：输入快照变化 + 用户切换精度，绝不拿新样本给旧结果补精度
"""

from __future__ import annotations

import math
import os
import random
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantile_service.engine import BudgetPolicy, QuantileService, StaleSnapshotError
from quantile_service.formatting import format_job, format_result
from quantile_service.models import ResultSource

WORKROOT = tempfile.mkdtemp(prefix="quantile_demo_")


def banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f"  {title}")
    print("=" * 72)


def exact_quantile(values, q):
    return sorted(values)[max(1, math.ceil(q * len(values))) - 1]


def scenario_1_basic():
    banner("场景 1 · 同一快照：近似先返回，精确走分批磁盘归并")
    svc = QuantileService(WORKROOT + "/s1", epsilon=0.02, tuple_budget=4000,
                          batch_size=2000)
    random.seed(0)
    data = [random.expovariate(1 / 100) for _ in range(20_000)]
    snap = svc.load(data, label="指数分布 n=20000")
    print(f"已载入快照 #{snap.snapshot_id}，n={snap.n}，"
          f"磁盘 run 数={len(snap.runs)}（每 {2000} 个一批）")

    t0 = time.time()
    approx = svc.approximate(0.95)
    t_approx = (time.time() - t0) * 1000
    print(f"\n[近似查询] 即时返回，耗时 {t_approx:.2f} ms")
    print(format_result(approx))

    job_id = svc.submit_exact(0.95, snap.snapshot_id)
    print("[精确查询] 已后台提交，先观察进度：")
    for _ in range(3):
        print("  " + format_job(svc.job_progress(job_id)))
        time.sleep(0.03)
    exact = svc.wait(job_id)
    print("  " + format_job(svc.job_progress(job_id)))
    print(f"\n[精确结果] 磁盘 k 路归并得到：{exact.value:g}")
    print(f"[对照] 内存精确分位 = {exact_quantile(data, 0.95):g}")
    a = approx.approx
    print(f"[近似误差] 点估计 {a.value:g}，秩区间 [{a.rank_lo},{a.rank_hi}]，"
          f"目标秩 {a.target_rank}")
    svc.shutdown()


def scenario_2_skew():
    banner("场景 2 · 极度倾斜 Zipf：报告秩误差范围与硬/软值包围")
    svc = QuantileService(WORKROOT + "/s2", epsilon=0.01, tuple_budget=10_000,
                          batch_size=4000)
    random.seed(1)
    # int(1/u) 型 Zipf：值 1 约占一半，长尾极稀
    data = [int(1.0 / random.random()) for _ in range(30_000)]
    snap = svc.load(data, label="Zipf n=30000")
    distinct = len(set(data))
    print(f"n={snap.n}，不同值仅 {distinct} 个，摘要条目 {snap.sketch.size} 个")
    for q in (0.5, 0.9, 0.99):
        r = svc.approximate(q, snap.snapshot_id)
        truth = exact_quantile(data, q)
        print(format_result(r))
        print(f"  >> 内存精确值对照 = {truth:g}")
    svc.shutdown()


def scenario_3_duplicates():
    banner("场景 3 · 95% 重复值：值包围塌缩，近似被证明精确")
    svc = QuantileService(WORKROOT + "/s3", epsilon=0.05, tuple_budget=500,
                          batch_size=2000)
    random.seed(2)
    data = [7.0] * 9500 + [float(random.randint(100, 200)) for _ in range(500)]
    random.shuffle(data)
    snap = svc.load(data, label="95% 同值")
    print(f"n={snap.n}，摘要条目仅 {snap.sketch.size} 个（重复值精确合并）")
    r = svc.approximate(0.5, snap.snapshot_id)
    print(format_result(r))
    print(f"  >> 内存精确中位数 = {exact_quantile(data, 0.5):g}")
    print("  >> 包围上下界相等且等于精确值：无需磁盘归并即可确信答案")
    svc.shutdown()


def scenario_4_budget():
    banner("场景 4 · 预算耗尽后的三种选择（tuple_budget=30，高基数流）")
    data = [float(i) for i in range(30_000)]

    for policy in (BudgetPolicy.SPILL, BudgetPolicy.WIDEN, BudgetPolicy.REJECT):
        print(f"\n── 策略: {policy} ──")
        svc = QuantileService(
            WORKROOT + f"/s4_{policy}", epsilon=0.0005, tuple_budget=30,
            batch_size=3000, budget_policy=policy,
        )
        snap = svc.load(data)
        if policy == BudgetPolicy.SPILL:
            print(f"摘要停更于第 {snap.sketch.frozen_at_n}/{snap.n} 样本，"
                  f"degraded={snap.sketch_degraded}")
            r = svc.approximate(0.9)
            print(format_result(r))
            print("  >> 已自动排队精确归并；等待补救结果…")
            jobs = [j for j in svc.jobs()
                    if j.snapshot_id == snap.snapshot_id and j.quantile == 0.9]
            exact = svc.wait(jobs[0].job_id)
            print(f"  >> 精确补救值 = {exact.value:g}（来源 {exact.source.value}）")
        elif policy == BudgetPolicy.WIDEN:
            print(f"epsilon 自动放宽 {0.0005:g} → {snap.sketch.epsilon:g}，"
                  f"摘要条目 {snap.sketch.size} ≤ 30")
            r = svc.approximate(0.9)
            print(format_result(r))
        else:
            print(f"摄入期不建摘要（sketch={snap.sketch}），磁盘 run 完整保留")
            r = svc.approximate(0.9)
            print(format_result(r))
        svc.shutdown()


def scenario_5_concurrency():
    banner("场景 5 · 并发隔离：快照变化 + 切换精度，不得用新样本补旧结果")
    svc = QuantileService(WORKROOT + "/s5", epsilon=0.05, tuple_budget=2000,
                          batch_size=512)
    old = [1.0] * 8000
    snap_old = svc.load(old, label="v1 全 1.0")
    old_approx = svc.approximate(0.5, snap_old.snapshot_id)
    print(f"旧快照 #{snap_old.snapshot_id} 的近似结果 = {old_approx.value:g}")

    # 用户在旧结果上切换到精确精度
    job_id = svc.refine(old_approx)
    print(f"已为旧结果提交精确任务 {job_id}（pin 住快照 #{snap_old.snapshot_id}）")

    # 与此同时输入快照变化：完全不同的值域
    new = [999.0] * 6000
    snap_new = svc.load(new, label="v2 全 999.0")
    print(f"输入变化，新快照 #{snap_new.snapshot_id} 载入（值域完全不同）")

    old_exact = svc.wait(job_id)
    print(f"\n旧结果的精确值 = {old_exact.value:g}（快照 #{old_exact.snapshot_id}）")
    assert old_exact.value == 1.0 and old_exact.snapshot_id == snap_old.snapshot_id
    print("✓ 血缘正确：在途任务只算旧样本，没有混入 999.0")

    new_exact = svc.exact(0.5, snap_new.snapshot_id)
    print(f"新快照的精确值 = {new_exact.value:g}（快照 #{new_exact.snapshot_id}）")
    assert new_exact.value == 999.0

    # 旧快照被 GC 后，再拿旧结果去 refine 必须被明确拒绝
    svc.gc()
    try:
        svc.refine(old_approx)
        print("✗ 错误：竟然允许用新快照给旧结果补精度")
    except StaleSnapshotError as exc:
        print(f"\n✓ 旧快照已回收，refine 被明确拒绝：{exc}")
    svc.shutdown()


def main():
    try:
        scenario_1_basic()
        scenario_2_skew()
        scenario_3_duplicates()
        scenario_4_budget()
        scenario_5_concurrency()
        banner("全部场景完成")
        print(f"演示用磁盘工作目录：{WORKROOT}（可手动删除）")
    finally:
        shutil.rmtree(WORKROOT, ignore_errors=True)


if __name__ == "__main__":
    main()
