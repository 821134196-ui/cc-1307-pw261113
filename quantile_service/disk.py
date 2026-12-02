"""分批磁盘归并（外部排序）—— 精确分位数路径。

内存放不下全部样本时：
1. ``spill_runs`` 按 ``batch_size`` 分批读入，每批内存排序后写成一个有序 run 文件；
2. ``external_quantile`` 用堆做 k 路归并，边归并边数秩，到达目标秩即返回，
   不需要物化完整的全局有序数组；
3. ``external_sorted_dump`` 供测试与校验使用，输出完整有序序列。

run 文件采用行分隔的 repr 浮点（标准库实现、人可读、无第三方依赖）。
"""

from __future__ import annotations

import heapq
import math
import os
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Optional, Sequence


@dataclass
class RunHandle:
    path: str
    count: int


class RunWriter:
    """把一个已排序批次落盘。"""

    def __init__(self, path: str):
        self.path = path
        self.count = 0
        self._fh = open(path, "w", encoding="ascii")

    def write_sorted(self, batch: Sequence[float]) -> None:
        for v in batch:
            self._fh.write(repr(float(v)))
            self._fh.write("\n")
            self.count += 1

    def close(self) -> RunHandle:
        self._fh.close()
        return RunHandle(self.path, self.count)

    def __enter__(self) -> "RunWriter":
        return self

    def __exit__(self, *exc) -> None:
        if not self._fh.closed:
            self._fh.close()


class _RunReader(Iterator[float]):
    """带缓冲的 run 读取器，支持堆归并所需的比较身份。"""

    __slots__ = ("_fh", "_buf", "_idx", "_path", "index")

    def __init__(self, run: RunHandle, index: int, buffer_size: int = 4096):
        self._fh = open(run.path, "r", encoding="ascii")
        self._buf: List[str] = []
        self._idx = 0
        self._path = run.path
        self.index = index  # 堆中并列时的稳定 tie-breaker
        self._refill()

    def _refill(self) -> None:
        self._buf = self._fh.readlines(1 << 16)
        self._idx = 0

    def __next__(self) -> float:
        if self._idx >= len(self._buf):
            self._refill()
            if not self._buf:
                self.close()
                raise StopIteration
        line = self._buf[self._idx]
        self._idx += 1
        return float(line)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def spill_runs(
    values: Iterable[float],
    workdir: str,
    batch_size: int,
) -> List[RunHandle]:
    """分批排序落盘，返回 run 句柄列表。"""
    os.makedirs(workdir, exist_ok=True)
    runs: List[RunHandle] = []
    batch: List[float] = []
    run_seq = 0
    for v in values:
        batch.append(float(v))
        if len(batch) >= batch_size:
            batch.sort()
            path = os.path.join(workdir, f"run_{run_seq:05d}.txt")
            with RunWriter(path) as w:
                w.write_sorted(batch)
            runs.append(w.close())
            run_seq += 1
            batch = []
    if batch:
        batch.sort()
        path = os.path.join(workdir, f"run_{run_seq:05d}.txt")
        with RunWriter(path) as w:
            w.write_sorted(batch)
        runs.append(w.close())
    return runs


def _merge_stream(runs: Sequence[RunHandle]) -> Iterator[float]:
    readers = [_RunReader(r, i) for i, r in enumerate(runs)]
    heap: List = []
    for reader in readers:
        try:
            heapq.heappush(heap, (next(reader), reader.index, reader))
        except StopIteration:
            reader.close()
    try:
        while heap:
            value, _, reader = heapq.heappop(heap)
            yield value
            try:
                heapq.heappush(heap, (next(reader), reader.index, reader))
            except StopIteration:
                reader.close()
    finally:
        for reader in readers:
            reader.close()


def external_quantile(
    runs: Sequence[RunHandle],
    n: int,
    q: float,
    progress_cb=None,
) -> float:
    """k 路归并数到目标最近秩 r*=ceil(q*n) 即返回精确分位值。"""
    if not runs:
        raise ValueError("no runs")
    if not 0.0 <= q <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    target_rank = max(1, math.ceil(q * n))
    rank = 0
    last_report = 0
    for v in _merge_stream(runs):
        rank += 1
        if progress_cb is not None and rank - last_report >= max(1, n // 20):
            progress_cb(rank)
            last_report = rank
        if rank == target_rank:
            if progress_cb is not None:
                progress_cb(rank)
            return v
    raise RuntimeError("merge stream ended before target rank")


def external_sorted_dump(runs: Sequence[RunHandle]) -> List[float]:
    """完整归并为有序列表（校验/测试用）。"""
    return list(_merge_stream(runs))


def delete_runs(runs: Iterable[RunHandle]) -> None:
    for r in runs:
        try:
            os.remove(r.path)
        except FileNotFoundError:
            pass
