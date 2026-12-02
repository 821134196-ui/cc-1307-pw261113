"""交互式分位数计算服务 REPL。

启动：python3 -i repl.py  或  python3 repl.py 后输入 help

支持的命令体现服务的全部能力与并发安全约定：
  load <n> <分布> [eps] [budget]   载入新快照（不修改旧快照）
  snaps                            列出所有快照
  approx <q> [snapshot_id]         近似查询（即时，附误差范围与来源）
  exact <q> [snapshot_id]          提交精确磁盘归并并等待
  refine <q> <snapshot_id>         在指定快照上切换到精确（严格血缘）
  jobs                             查看后台精确任务进度
  gc                               回收无引用的旧快照
  policy <spill|widen|reject>      切换预算策略（影响之后的 load）
  help / quit
"""

from __future__ import annotations

import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quantile_service.engine import (  # noqa: E402
    BudgetPolicy,
    QuantileService,
    StaleSnapshotError,
)
from quantile_service.formatting import format_job, format_result  # noqa: E402

HELP = __doc__


def gen_data(spec: str, n: int):
    """生成演示分布：uniform / gauss / zipf / dup / constant / bimodal。"""
    rnd = random.Random(hash((spec, n)) & 0xFFFFFFFF)
    if spec == "uniform":
        return [rnd.uniform(0, 1000) for _ in range(n)]
    if spec == "gauss":
        return [rnd.gauss(500, 80) for _ in range(n)]
    if spec == "zipf":  # 极度倾斜，约一半样本等于 1
        return [int(1.0 / rnd.random()) for _ in range(n)]
    if spec == "dup":  # 95% 重复值
        data = [7.0] * int(n * 0.95) + [rnd.uniform(100, 200) for _ in range(n - int(n * 0.95))]
        rnd.shuffle(data)
        return data
    if spec == "constant":
        return [3.14] * n
    if spec == "bimodal":
        half = n // 2
        return [rnd.gauss(100, 5) for _ in range(half)] + \
               [rnd.gauss(900, 5) for _ in range(n - half)]
    raise ValueError(f"未知分布 {spec}；可选 uniform/gauss/zipf/dup/constant/bimodal")


class Repl:
    def __init__(self):
        self.workroot = tempfile.mkdtemp(prefix="quantile_repl_")
        self.svc = QuantileService(
            self.workroot, epsilon=0.02, tuple_budget=2000,
            batch_size=5000, budget_policy=BudgetPolicy.SPILL,
        )

    # ------------------------------------------------------------------ #
    def do_load(self, parts):
        n = int(parts[1])
        spec = parts[2]
        if len(parts) >= 4:
            self.svc.epsilon = float(parts[3])
        if len(parts) >= 5:
            self.svc.tuple_budget = int(parts[4])
        data = gen_data(spec, n)
        snap = self.svc.load(data, label=f"{spec} n={n}")
        degraded = "（摘要已停更）" if snap.sketch_degraded else ""
        sketch_n = snap.sketch.size if snap.sketch is not None else 0
        print(f"✓ 新快照 #{snap.snapshot_id}  n={snap.n}  磁盘runs={len(snap.runs)}  "
              f"摘要条目={sketch_n}{degraded}  策略={self.svc.budget_policy}")

    def do_snaps(self, parts):
        snaps = self.svc.store.list_snapshots()
        if not snaps:
            print("（暂无快照，先 load）")
            return
        for s in snaps:
            sketch_n = s.sketch.size if s.sketch is not None else 0
            print(f"  #{s.snapshot_id} n={s.n:7d} runs={len(s.runs):3d} "
                  f"摘要={sketch_n:5d} refs={s.refs} pinned={s.pinned} "
                  f"label={s.label!r}")

    def do_approx(self, parts):
        q = float(parts[1])
        sid = int(parts[2]) if len(parts) > 2 else None
        print(format_result(self.svc.approximate(q, sid)))

    def do_exact(self, parts):
        q = float(parts[1])
        sid = int(parts[2]) if len(parts) > 2 else None
        job_id = self.svc.submit_exact(q, sid)
        print("已提交精确归并任务，等待完成…")
        result = self.svc.wait(job_id)
        print(format_job(self.svc.job_progress(job_id)))
        print(format_result(result))

    def do_refine(self, parts):
        q = float(parts[1])
        sid = int(parts[2])
        # 先在该快照上拿近似结果（携带血缘），再切换精度
        try:
            approx = self.svc.approximate(q, sid)
        except KeyError:
            print(f"✗ 被拒绝：snapshot {sid} 已被回收，无法为旧结果补精度；"
                  "请基于当前快照重新提交查询（绝不混用新样本）")
            return
        try:
            job_id = self.svc.refine(approx)
            result = self.svc.wait(job_id)
            print(f"✓ 精确化完成，严格绑定快照 #{sid}：")
            print(format_result(result))
        except StaleSnapshotError as exc:
            print(f"✗ 被拒绝：{exc}")

    def do_jobs(self, parts):
        jobs = self.svc.jobs()
        if not jobs:
            print("（暂无后台任务）")
        for p in jobs:
            print("  " + format_job(p))

    def do_gc(self, parts):
        victims = self.svc.gc()
        print(f"回收快照: {victims if victims else '无（最新快照或被 pin 的快照保留）'}")

    def do_policy(self, parts):
        policy = parts[1]
        if policy not in (BudgetPolicy.SPILL, BudgetPolicy.WIDEN, BudgetPolicy.REJECT):
            print(f"未知策略 {policy}")
            return
        self.svc.budget_policy = policy
        print(f"预算策略已切换为 {policy}（影响之后的 load）")

    def loop(self):
        print(HELP)
        while True:
            try:
                line = input("quantile> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            parts = line.split()
            cmd = parts[0].lower()
            if cmd in ("quit", "exit", "q"):
                break
            if cmd == "help":
                print(HELP)
                continue
            handler = {
                "load": self.do_load, "snaps": self.do_snaps,
                "approx": self.do_approx, "exact": self.do_exact,
                "refine": self.do_refine, "jobs": self.do_jobs,
                "gc": self.do_gc, "policy": self.do_policy,
            }.get(cmd)
            if handler is None:
                print(f"未知命令 {cmd}，输入 help 查看用法")
                continue
            try:
                handler(parts)
            except Exception as exc:  # noqa: BLE001 - REPL 容错
                print(f"错误: {exc}")
        self.shutdown()

    def shutdown(self):
        self.svc.shutdown()
        shutil.rmtree(self.workroot, ignore_errors=True)
        print("已关闭服务并清理磁盘工作目录")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        # 非交互演示：脚本化跑一串命令
        repl = Repl()
        scripted = [
            "load 20000 gauss 0.02 2000",
            "approx 0.9",
            "load 30000 zipf 0.01 10000",
            "snaps",
            "approx 0.5 1",
            "refine 0.5 1",
            "gc",
            "refine 0.5 1",
            "quit",
        ]
        for line in scripted:
            print(f"\nquantile> {line}")
            parts = line.split()
            if parts[0] == "quit":
                repl.shutdown()
                return
            {
                "load": repl.do_load, "snaps": repl.do_snaps,
                "approx": repl.do_approx, "refine": repl.do_refine,
                "gc": repl.do_gc,
            }[parts[0]](parts)
        return
    Repl().loop()


if __name__ == "__main__":
    main()
