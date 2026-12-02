"""终端结果的人类可读格式化：把误差范围、来源、血缘讲清楚。"""

from __future__ import annotations

from .models import ApproxResult, JobProgress, QuantileResult, ResultSource

SOURCE_LABEL = {
    ResultSource.APPROX: "近似(摘要·保证内)",
    ResultSource.APPROX_DEGRADED: "近似(预算耗尽·已停更)",
    ResultSource.WIDENED: "近似(放宽精度重建)",
    ResultSource.EXACT_DISK: "精确(磁盘分批归并)",
}


def _bar(width: int) -> str:
    return "─" * width


def format_approx(r: ApproxResult) -> str:
    lines = [
        f"  分位 q={r.quantile:<5} 点估计 = {r.value:g}",
        f"  目标秩 r*={r.target_rank}（n={r.n}，ε={r.epsilon:g}）",
    ]
    if r.envelope_hard:
        # 命中纯质心：值被证明精确，质心覆盖的整段秩都对应同一个真实值，
        # 因而无论区间多宽，分位答案的有效误差为 0
        lines.append(
            f"  秩覆盖: 该真实值占据秩 [{r.rank_lo}, {r.rank_hi}]（含目标秩 "
            f"{r.target_rank}）；值唯一 ⇒ 有效秩误差 0"
        )
    else:
        bound = max(r.rank_hi - r.target_rank, r.target_rank - r.rank_lo)
        lines.append(
            f"  秩误差范围: 真实分位点的秩 ∈ [{r.rank_lo}, {r.rank_hi}]"
            f"  （|误差| ≤ {bound} 秩，理论界 εn={r.epsilon * r.n:.1f}）"
        )
    if r.envelope_hard:
        lines.append(
            f"  值包围(硬): [{r.value_lo:g}, {r.value_hi:g}]"
            + ("  ← 塌缩为单点，近似被证明精确" if r.value_lo == r.value_hi else "")
        )
    else:
        lines.append(
            f"  值包围(参考): [{r.value_lo:g}, {r.value_hi:g}]"
            "  ← 混合质心，秩保证严格、值边界为真实样本极值参考"
        )
    lines.append(
        f"  预算: {r.tuples_used}/{r.tuple_budget} 个摘要条目   "
        f"来源: {SOURCE_LABEL.get(r.source, r.source.value)}"
    )
    if r.note:
        lines.append(f"  说明: {r.note}")
    return "\n".join(lines)


def format_result(r: QuantileResult) -> str:
    head = (
        f"┌─ 结果  快照 #{r.snapshot_id}  q={r.quantile}  "
        f"{'【精确】' if r.exact else '【近似】'}"
    )
    body = format_approx(r.approx) if r.approx else "  (无摘要细节)"
    tail = "└" + _bar(60)
    return f"{head}\n{body}\n{tail}"


def format_job(p: JobProgress) -> str:
    bar_len = 24
    filled = int(bar_len * p.fraction)
    bar = "█" * filled + "░" * (bar_len - filled)
    return (
        f"任务 {p.job_id}  快照#{p.snapshot_id} q={p.quantile}  "
        f"[{p.status.value:7s}] {bar} {p.fraction:3.0%} "
        f"({p.runs_merged}/{p.total_runs} runs)"
    )
