"""Pass 2: turn staged partitions into events.parquet and profiles.parquet.

Work goes one customer range at a time. For each range we read its staged
rows, melt them into key/value rows, apply the snapshot "changes only" rule,
sort, and group the rows into events - on the GPU when there is one - and
then build the same customers' profiles. Ranges are sized so the whole step
fits under the RAM cap (and the GPU cap), and the size is re-measured after
every range, so a heavier-than-expected client shrinks the next one.

Ranges follow customer order, so the files come out sorted by customer id.
"""

from __future__ import annotations

import os
import queue
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .customers import Customers
from .engine import Engine, GpuOutOfMemory, collect_where, probe_steps
from .report import FieldTally
from .resources import Budget, PeakMemory, process_rss
from .shapes import UID_SHIFT, changes_only, master_attributes, master_latest, \
    master_lifelong, melt_table, sort_events
from .stage import GROWTH, TablePlan, first_code, read_partition

# the contract, imported from pragmatiq when it is installed so the two can
# never drift; the copy keeps this package usable on its own
try:
    from pragmatiq.core.schema import EVENTS_SCHEMA, PROFILES_SCHEMA
except ImportError:  # pragma: no cover - exercised only without pragmatiq
    EVENTS_SCHEMA = pa.schema([
        pa.field("user_id", pa.string(), nullable=False),
        pa.field("ts", pa.timestamp("us"), nullable=False),
        pa.field("source", pa.string(), nullable=False),
        pa.field("fields", pa.map_(pa.string(), pa.string()), nullable=False),
    ])
    PROFILES_SCHEMA = pa.schema([
        pa.field("user_id", pa.string(), nullable=False),
        pa.field("as_of", pa.timestamp("us"), nullable=False),
        pa.field("attributes", pa.map_(pa.string(), pa.string()), nullable=False),
        pa.field("lifelong", pa.list_(pa.struct([
            pa.field("key", pa.string()),
            pa.field("ts", pa.timestamp("us"))])), nullable=False),
    ])

# rows per parquet row group in the output. Fixed, not tied to how ranges
# were cut, so the same input gives byte-identical files on any machine.
# Well under fluxtra's 4M-row limit for parallel tokenizing.
ROW_GROUP_ROWS = 131_072

# share of the free RAM (and of the GPU cap) one range may use
RAM_SHARE = 0.7
GPU_SHARE = 0.8

# first guesses for the memory one staged value costs while a range is built.
# Deliberately high; the measured figure replaces them after the first range.
START_RAM_BYTES = 256.0
START_GPU_BYTES = 160.0
MIN_BYTES = 32.0

# Arrow's plain string and map columns use 32-bit offsets, so no single array
# may pass 2**31 values or 2**31 bytes of text. Events and profiles are built
# in pieces well under both, cut on event and customer boundaries.
PIECE_ROWS = 1 << 24            # key/value rows per piece
PIECE_BYTES = 1 << 29           # bytes of value text per piece
MAX_UNITS_PER_RANGE = 1 << 30


@dataclass
class BuildStats:
    """What pass 2 did."""

    ranges: int = 0
    events_written: int = 0
    profiles_written: int = 0
    events_by_table: dict[int, int] = field(default_factory=dict)    # ordinal -> events
    no_fields_by_table: dict[int, int] = field(default_factory=dict) # rows with every field empty
    customers_with_events: int = 0
    peak_rss: int = 0
    over_cap: int = 0
    seconds: float = 0.0
    depth: int = 1
    # seconds per part: read, compute, to_events, tally, write_events, profiles,
    # learn; with the pipeline on, also the time each stage waited on a queue
    timings: dict[str, float] = field(default_factory=dict)


class Timings:
    """Seconds per named part, safe to add to from several threads."""

    def __init__(self) -> None:
        self.totals: dict[str, float] = {}
        self._lock = threading.Lock()

    def add(self, part: str, seconds: float) -> None:
        with self._lock:
            self.totals[part] = self.totals.get(part, 0.0) + seconds


def _fail_point(stage: str, count: int) -> None:
    """Test hook: FLUXTRA_INTAKE_FAIL_AT=<stage>:<n> raises at the n-th range of
    that stage, so tests can prove a failure anywhere stops cleanly."""
    spec = os.environ.get("FLUXTRA_INTAKE_FAIL_AT", "")
    if spec and spec == f"{stage}:{count}":
        raise RuntimeError(f"injected failure at {spec}")


# ---------------------------------------------------------------- output files

class RowGroupWriter:
    """Write a parquet file in row groups of exactly ROW_GROUP_ROWS rows.

    Rows arrive in pieces of whatever size a range produced; they are
    regrouped here so the file layout depends only on the data.
    """

    def __init__(self, path: Path, schema: pa.Schema):
        self.path = path
        self.schema = schema
        self.writer = pq.ParquetWriter(str(path), schema, compression="zstd")
        self.pending: list[pa.Table] = []
        self.pending_rows = 0
        self.rows = 0

    def add(self, table: pa.Table) -> None:
        if table.num_rows == 0:
            return
        self.pending.append(table)
        self.pending_rows += table.num_rows
        while self.pending_rows >= ROW_GROUP_ROWS:
            self._flush(ROW_GROUP_ROWS)

    def _flush(self, n: int) -> None:
        joined = pa.concat_tables(self.pending)
        # one contiguous chunk per column, so page boundaries cannot depend
        # on where the pieces happened to join
        group = joined.slice(0, n).combine_chunks()
        self.writer.write_table(group, row_group_size=n)
        self.rows += n
        rest = joined.slice(n)
        # a slice is a view, and would keep the whole previous range's buffers
        # alive while the next range is built; copy the few rows left over
        if rest.num_rows:
            rest = rest.take(pa.array(np.arange(rest.num_rows)))
        self.pending = [rest] if rest.num_rows else []
        self.pending_rows = rest.num_rows

    def close(self) -> None:
        if self.pending_rows:
            self._flush(self.pending_rows)
        self.writer.close()


# ---------------------------------------------------------------- choosing ranges

class RangePlanner:
    """Cut customer ranges whose build fits in memory.

    The cost of a customer is the staged rows plus field values they hold,
    known exactly from pass 1. Bytes per unit of cost start as a cautious
    guess and are replaced by what each finished range actually used.

    A range is always sized so it also fits on the CPU. If the GPU later
    fails or runs out of memory, the same range is rebuilt on the CPU, and
    that must not be what pushes the machine out of RAM. So the RAM estimate
    is learned from CPU runs, and a GPU run may only raise it, never lower it.
    """

    def __init__(self, cost_by_code: np.ndarray, n_partitions: int,
                 budget: Budget, engine: Engine, depth: int = 1):
        self.prefix = np.concatenate(([0], np.cumsum(cost_by_code, dtype=np.int64)))
        self.n_customers = len(cost_by_code)
        self.n_partitions = n_partitions
        self.budget = budget
        self.engine = engine
        # with the pipeline on, up to `depth` ranges share the RAM at once (one
        # being read, one built, one written), so each gets 1/depth of it. The
        # GPU only ever holds the one range being built, so its share is not split.
        self.depth = max(int(depth), 1)
        # the reader thread plans while the writer thread learns
        self.lock = threading.RLock()
        # measured against a floor, with the same three safety rules as the
        # pass 1 batch sizer (see stage.BatchSizer): lowest size between
        # ranges, no-growth readings ignored, at most GROWTH times bigger
        self.floor = process_rss()
        self.ram_bytes = START_RAM_BYTES
        self.gpu_bytes = START_GPU_BYTES
        self.last_units = 0

    def units(self, lo: int, hi: int) -> int:
        return int(self.prefix[hi] - self.prefix[lo])

    def ram_units(self) -> float:
        """How many units of cost fit in all the RAM this pass may use."""
        with self.lock:
            return max(self.budget.ram_cap - self.floor, 0) * RAM_SHARE / self.ram_bytes

    def target(self) -> float:
        """How many units of cost the next range may hold."""
        with self.lock:
            ram = self.ram_units() / self.depth
            if self.engine.is_gpu and self.budget.gpu_cap:
                ram = min(ram, self.budget.gpu_cap * GPU_SHARE / self.gpu_bytes)
            # the first range is a probe; after that, grow a step at a time
            step = ram / 4 if not self.last_units else self.last_units * GROWTH
            return max(min(ram, step, MAX_UNITS_PER_RANGE), 1.0)

    def part_of(self, code: int) -> int:
        return code * self.n_partitions // self.n_customers

    def next_range(self, lo: int) -> int:
        """The end (exclusive) of the range that starts at code ``lo``."""
        target = self.target()
        return self._cut(lo, target)

    def _cut(self, lo: int, target: float) -> int:
        p = self.part_of(lo)
        first = first_code(p, self.n_customers, self.n_partitions)

        # starting on a partition boundary: take as many whole partitions as fit
        if lo == first:
            end_p = p
            while end_p < self.n_partitions:
                nxt = first_code(end_p + 1, self.n_customers, self.n_partitions)
                if self.units(first, nxt) > target:
                    break
                end_p += 1
            if end_p > p:
                return first_code(end_p, self.n_customers, self.n_partitions)

        # one partition is more than fits: cut it by customer, never splitting one
        limit = first_code(p + 1, self.n_customers, self.n_partitions)
        hi = int(np.searchsorted(self.prefix, self.prefix[lo] + target, side="right")) - 1
        return min(max(hi, lo + 1), limit)

    def learn(self, lo: int, hi: int, peak: int, where: str,
              units_in_flight: int | None = None) -> None:
        """Update bytes-per-unit from a finished range.

        ``units_in_flight`` is the most units held at once while this range was
        alive. With the pipeline on, the peak covers every range in flight, not
        just this one, so it is divided by all of them.
        """
        units = self.units(lo, hi)
        if units <= 0:
            return
        with self.lock:
            self.last_units = units
            self.floor = min(self.floor, process_rss())
            used = peak - self.floor
            if used <= 0:
                return
            seen = max(used / max(units_in_flight or units, units) * 1.2, MIN_BYTES)
            if seen > self.ram_bytes:
                # a heavier range takes effect at once, whatever ran it
                self.ram_bytes = seen
            elif where == "cpu":
                # only a CPU run may ease the estimate down: it is the fallback
                self.ram_bytes = 0.8 * self.ram_bytes + 0.2 * seen

    def gpu_too_small(self) -> None:
        """The GPU ran out of memory: plan smaller ranges for it from now on."""
        with self.lock:
            self.gpu_bytes *= 1.5


# ---------------------------------------------------------------- reading a range

class RangeReader:
    """Read one range's staged rows, table by table.

    Ranges do not always end on a partition boundary, and then the next range
    starts inside the same partition. Re-reading it from disk was measured at
    about 6 reads per partition on the laptop, so the last partition of each
    table is kept until the next range has used it. Rows are still filtered to
    [lo, hi), so the output does not change.
    """

    def __init__(self, stage_dir: Path, n_customers: int, n_partitions: int):
        self.stage_dir = stage_dir
        self.n_customers = n_customers
        self.n_partitions = n_partitions
        self.cache: dict[str, tuple[int, pl.DataFrame | None]] = {}

    def read(self, plan: TablePlan, parts: range, lo: int, hi: int,
             aligned: bool) -> pl.DataFrame | None:
        folder = self.stage_dir / plan.name
        frames, last = [], None
        for p in parts:
            hit = self.cache.get(plan.name)
            df = hit[1] if hit is not None and hit[0] == p else \
                read_partition(folder, p, plan.chunks)
            last = df
            if df is not None and df.height:
                frames.append(df)
        # keep the last partition only if the next range will start inside it
        end = first_code(parts[-1] + 1, self.n_customers, self.n_partitions)
        if hi < end:
            self.cache[plan.name] = (parts[-1], last)
        else:
            self.cache.pop(plan.name, None)
        if not frames:
            return None
        df = pl.concat(frames, how="vertical", rechunk=False)
        if not aligned:
            df = df.filter((pl.col("code") >= lo) & (pl.col("code") < hi))
        return df


# ---------------------------------------------------------------- events

def _events_plan(frames: list[tuple[TablePlan, pl.DataFrame]], key_dtype,
                 engine: Engine, planner: RangePlanner, label: str) -> pl.LazyFrame:
    """The melt-diff-sort for one range.

    Two steps, so each can run wherever it is supported: the snapshot diff
    first, then the melt and sort of everything together, which is the heavy
    part and the one we most want on the GPU.
    """
    longs = []
    snapshots = []
    for plan, df in frames:
        long = melt_table(df.lazy(), plan.staged, plan.key_ids, key_dtype, plan.is_snapshot)
        if plan.is_snapshot and plan.tmap.emit == "changes_only":
            snapshots.append(changes_only(long))
        elif plan.is_snapshot:
            longs.append(long.drop("_subject"))
        else:
            longs.append(long)

    if snapshots:
        diffed, _where = _run_step(pl.concat(snapshots, how="vertical"), engine, planner,
                                   f"{label} snapshots", "snapshots")
        longs.append(diffed.lazy())
    return sort_events(pl.concat(longs, how="vertical"))


def _run_step(lf: pl.LazyFrame, engine: Engine, planner: RangePlanner,
              label: str, step: str) -> tuple[pl.DataFrame, str]:
    """Run one step, rebuilding the range on the CPU if the GPU is too small.

    Ranges are sized to fit on the CPU (see RangePlanner), so this fallback
    cannot be the thing that runs the machine out of RAM.
    """
    try:
        return collect_where(lf, engine, label, step)
    except GpuOutOfMemory as exc:
        planner.gpu_too_small()
        print("    %s did not fit on the GPU (%s); this range runs on the cpu"
              % (label, str(exc).splitlines()[0][:120]))
        t0 = time.time()
        df = lf.collect()
        engine.runs["cpu"] += 1
        print("    %-34s %10s rows   %6.2fs  [cpu]" % (label, format(df.height, ","),
                                                     time.time() - t0))
        return df, "cpu"


def _event_pieces(long: pl.DataFrame) -> list[tuple[int, int]]:
    """Row ranges of ``long`` that each start and end on an event boundary.

    Each piece stays under PIECE_ROWS rows and PIECE_BYTES of value text, so
    its map column fits Arrow's 32-bit offsets however big the range was.
    """
    n = long.height
    if n == 0:
        return []
    uid = long.get_column("uid").to_numpy()
    starts = np.flatnonzero(np.concatenate(([True], uid[1:] != uid[:-1])))
    text = np.cumsum(long.get_column("value").str.len_bytes().fill_null(0).to_numpy(),
                     dtype=np.int64)

    pieces, a = [], 0
    while a < n:
        # the furthest event start that keeps the piece under both limits
        row_limit = a + PIECE_ROWS
        byte_limit = np.searchsorted(text, (text[a - 1] if a else 0) + PIECE_BYTES, side="right")
        limit = min(row_limit, byte_limit, n)
        i = np.searchsorted(starts, limit, side="right") - 1
        b = int(starts[i]) if limit < n else n
        if b <= a:
            # a single event bigger than a piece: give it a piece of its own
            nxt = np.searchsorted(starts, a, side="right")
            b = int(starts[nxt]) if nxt < starts.size else n
        pieces.append((a, b))
        a = b
    return pieces


def _to_events(long: pl.DataFrame, customer_ids: pa.Array, key_names: pa.Array,
               source_names: pa.Array) -> tuple[pa.Table, np.ndarray, np.ndarray]:
    """Sorted key/value rows (one piece) to one row per event, with a real Arrow map.

    Returns the table plus each event's customer code and table ordinal, for
    the counts.
    """
    uid = long.get_column("uid").to_numpy()
    n = uid.size
    if n == 0:
        empty = pa.table({name: pa.array([], type=f.type)
                          for name, f in zip(EVENTS_SCHEMA.names, EVENTS_SCHEMA)},
                         schema=EVENTS_SCHEMA)
        return empty, np.empty(0, np.int64), np.empty(0, np.int64)
    if n >= (1 << 31):
        raise ValueError(f"{n:,} values in one piece overflow a 32-bit map offset")

    # an event is a run of rows sharing one id; the sort keeps each run together
    starts = np.flatnonzero(np.concatenate(([True], uid[1:] != uid[:-1])))
    offsets = np.concatenate((starts, [n])).astype(np.int32)

    codes = long.get_column("code").to_numpy()[starts].astype(np.int64)
    ordinals = (uid[starts] >> UID_SHIFT).astype(np.int64)
    key_ids = pa.array(long.get_column("key_id").to_numpy().astype(np.int64))

    fields = pa.MapArray.from_arrays(
        pa.array(offsets, pa.int32()),
        key_names.take(key_ids),
        long.get_column("value").to_arrow().cast(pa.string()))

    ts = long.get_column("ts").to_arrow().cast(pa.timestamp("us")).take(pa.array(starts))
    table = pa.table({
        "user_id": customer_ids.take(pa.array(codes)).cast(pa.string()),
        "ts": ts,
        "source": source_names.take(pa.array(ordinals)),
        "fields": fields,
    }, schema=EVENTS_SCHEMA)
    return table, codes, ordinals


# ---------------------------------------------------------------- profiles

def _profile_parts(masters: list[tuple[TablePlan, pl.DataFrame]], event_codes: np.ndarray,
                   now: datetime) -> tuple[np.ndarray, pl.DataFrame, pl.DataFrame, pl.Series]:
    """(customer codes, attributes, milestones, as_of) for one range, all sorted by code.

    Every master customer gets a row, and so does every customer with events.
    A later master wins when two carry the same attribute; within a master the
    later source row wins. Milestones are ordered by time, then name. as_of
    comes from the latest master that has one, then the latest source row.
    """
    attrs_parts, life_parts, as_of_parts, code_parts = [], [], [], []
    for master_ord, (plan, df) in enumerate(masters):
        lf = master_latest(df.lazy(), plan.tmap)
        code_parts.append(lf.select("code"))
        attrs_parts.append(master_attributes(lf, plan.staged, plan.keys, master_ord))
        life_cols = [f"l{i}" for i in range(len(plan.lifelong))]
        life_parts.append(master_lifelong(lf, life_cols, plan.lifelong))
        if plan.tmap.as_of:
            as_of_parts.append(lf.select(pl.col("code"),
                                         pl.lit(master_ord, dtype=pl.Int32).alias("_master"),
                                         pl.col("_row"), pl.col("_as_of"))
                                 .filter(pl.col("_as_of").is_not_null()))

    # who gets a profile row
    users = pl.Series("code", event_codes, dtype=pl.UInt32)
    if code_parts:
        users = pl.concat([users, pl.concat(code_parts).collect().get_column("code")])
    users = users.unique().sort()

    # attributes: later master, then later row, wins per key
    if attrs_parts:
        attrs = (pl.concat(attrs_parts).collect()
                   .sort(["code", "key", "_master", "_row"])
                   .unique(subset=["code", "key"], keep="last", maintain_order=True))
    else:
        attrs = pl.DataFrame(schema={"code": pl.UInt32, "key": pl.String, "value": pl.String})

    if life_parts:
        life = pl.concat(life_parts).collect().sort(["code", "ts", "key"])
    else:
        life = pl.DataFrame(schema={"code": pl.UInt32, "key": pl.String, "ts": pl.Datetime("us")})

    # as_of: sorted on every column that could tie, so the pick is the same every run
    as_of = pl.DataFrame({"code": users}).lazy()
    if as_of_parts:
        known = (pl.concat(as_of_parts).sort(["code", "_master", "_row", "_as_of"])
                   .unique(subset=["code"], keep="last", maintain_order=True)
                   .select("code", "_as_of"))
        as_of = as_of.join(known, on="code", how="left", maintain_order="left")
    else:
        as_of = as_of.with_columns(pl.lit(None, dtype=pl.Datetime("us")).alias("_as_of"))
    as_of = as_of.select(pl.col("_as_of").fill_null(pl.lit(now, dtype=pl.Datetime("us")))) \
                 .collect().get_column("_as_of")

    return users.to_numpy().astype(np.int64), attrs, life, as_of


def _profile_pieces(user_codes: np.ndarray, a_starts: np.ndarray,
                    l_starts: np.ndarray) -> list[tuple[int, int]]:
    """User ranges whose attributes and milestones each fit 32-bit offsets."""
    n = user_codes.size
    pieces, a = [], 0
    while a < n:
        b = min(n, np.searchsorted(a_starts, a_starts[a] + PIECE_ROWS, side="right") - 1,
                np.searchsorted(l_starts, l_starts[a] + PIECE_ROWS, side="right") - 1)
        b = max(int(b), a + 1)
        pieces.append((a, b))
        a = b
    return pieces


def _profile_tables(masters: list[tuple[TablePlan, pl.DataFrame]], event_codes: np.ndarray,
                    customer_ids: pa.Array, now: datetime) -> list[pa.Table]:
    """Profiles for one range, as one or more tables in customer order."""
    user_codes, attrs, life, as_of = _profile_parts(masters, event_codes, now)
    if user_codes.size == 0:
        return []

    a_codes = attrs.get_column("code").to_numpy()
    l_codes = life.get_column("code").to_numpy()
    a_starts = np.concatenate((np.searchsorted(a_codes, user_codes, side="left"), [attrs.height]))
    l_starts = np.concatenate((np.searchsorted(l_codes, user_codes, side="left"), [life.height]))

    tables = []
    for a, b in _profile_pieces(user_codes, a_starts, l_starts):
        a_lo, a_hi = int(a_starts[a]), int(a_starts[b])
        l_lo, l_hi = int(l_starts[a]), int(l_starts[b])
        piece_attrs = attrs.slice(a_lo, a_hi - a_lo)
        piece_life = life.slice(l_lo, l_hi - l_lo)

        attributes = pa.MapArray.from_arrays(
            pa.array((a_starts[a:b + 1] - a_lo).astype(np.int32), pa.int32()),
            piece_attrs.get_column("key").to_arrow().cast(pa.string()),
            piece_attrs.get_column("value").to_arrow().cast(pa.string()))
        milestones = pa.StructArray.from_arrays(
            [piece_life.get_column("key").to_arrow().cast(pa.string()),
             piece_life.get_column("ts").to_arrow().cast(pa.timestamp("us"))],
            names=["key", "ts"])
        lifelong = pa.ListArray.from_arrays(
            pa.array((l_starts[a:b + 1] - l_lo).astype(np.int32), pa.int32()), milestones)

        tables.append(pa.table({
            "user_id": customer_ids.take(pa.array(user_codes[a:b])).cast(pa.string()),
            "as_of": as_of.slice(a, b - a).to_arrow().cast(pa.timestamp("us")),
            "attributes": attributes,
            "lifelong": lifelong,
        }, schema=PROFILES_SCHEMA))
    return tables


# ---------------------------------------------------------------- the whole pass
#
# Each range goes through three stages:
#
#   read     its staged rows from disk                         (reader)
#   compute  melt, diff, sort - on the GPU when there is one   (main thread)
#   write    group into events, count, write; build profiles   (writer)
#
# With --pipeline-depth 1 the three run one after another in the main thread,
# exactly as before. With depth N > 1 the reader and the writer get a thread
# each, joined by FIFO queues, so while range k is on the GPU, range k+1 is
# being read and range k-1 written. FIFO keeps customer order, so the files
# come out byte-identical to the one-thread run.

@dataclass
class RangeWork:
    """One range, read from disk and ready to build."""

    lo: int
    hi: int
    label: str
    units: int
    frames: list[tuple[TablePlan, pl.DataFrame]]
    masters: list[tuple[TablePlan, pl.DataFrame]]
    no_fields: dict[int, int]
    slot: "_Slot | None" = None


@dataclass
class Built:
    """One range after the melt-diff-sort, ready to write."""

    work: RangeWork
    long: pl.DataFrame | None
    where: str


class _Slot:
    """The memory one range saw while it was alive (read -> written)."""

    def __init__(self, rss: int, units_in_flight: int):
        self.peak = rss
        self.units_in_flight = units_in_flight


class _Flight:
    """Ranges between "admitted for reading" and "written".

    The reader may admit a new range only while everything in flight, plus the
    new one, fits in the RAM this pass may use - or when nothing is in flight,
    so the pass always makes progress. One sampler thread follows the process
    RSS and records, for every range in flight, the highest RSS and the most
    units held at once during its life, which is what RangePlanner.learn needs.
    """

    def __init__(self, stop: threading.Event, interval: float = 0.02):
        self.units = 0
        self.slots: list[_Slot] = []
        self.cond = threading.Condition()
        self.stop = stop
        self.interval = interval
        self._thread = threading.Thread(target=self._watch, name="intake-rss", daemon=True)
        self._done = threading.Event()
        self._thread.start()

    def _watch(self) -> None:
        while not self._done.is_set():
            rss = process_rss()
            with self.cond:
                for s in self.slots:
                    if rss > s.peak:
                        s.peak = rss
            time.sleep(self.interval)

    def admit(self, units: int, limit: float) -> _Slot:
        with self.cond:
            while self.units and self.units + units > limit:
                if self.stop.is_set():
                    raise _Stopped()
                self.cond.wait(0.1)
            self.units += units
            slot = _Slot(process_rss(), self.units)
            for s in self.slots:
                s.units_in_flight = max(s.units_in_flight, self.units)
            self.slots.append(slot)
            return slot

    def release(self, slot: _Slot, units: int) -> None:
        with self.cond:
            slot.peak = max(slot.peak, process_rss())
            self.slots.remove(slot)
            self.units -= units
            self.cond.notify_all()

    def close(self) -> None:
        self._done.set()
        self._thread.join()


class _Stopped(Exception):
    """Another stage failed; this one stops quietly."""


@dataclass
class _Pass:
    """Everything the three stages share. Each field has one owner thread."""

    event_plans: list[TablePlan]
    master_plans: list[TablePlan]
    n_customers: int
    n_partitions: int
    key_dtype: object
    now: datetime
    engine: Engine
    budget: Budget
    customer_ids: pa.Array
    names: pa.Array
    sources: pa.Array
    planner: RangePlanner                 # shared, has its own lock
    reader: RangeReader                   # reader thread
    events_out: RowGroupWriter            # writer thread
    profiles_out: RowGroupWriter          # writer thread
    tally: FieldTally                     # writer thread
    stats: BuildStats                     # writer thread
    events_per_customer: np.ndarray       # writer thread
    timings: Timings
    counts: dict[str, int] = field(default_factory=lambda: {"read": 0, "compute": 0,
                                                            "write": 0})
    written_to: int = 0                   # writer: the next range must start here


def _read_stage(ctx: _Pass, lo: int, flight: _Flight | None) -> RangeWork:
    """Cut the next range and read its staged rows."""
    ctx.counts["read"] += 1
    _fail_point("reader", ctx.counts["read"])
    planner = ctx.planner
    hi = planner.next_range(lo)
    units = planner.units(lo, hi)
    slot = flight.admit(units, planner.ram_units()) if flight is not None else None
    t0 = time.perf_counter()
    parts = range(planner.part_of(lo), planner.part_of(hi - 1) + 1)
    aligned = (lo == first_code(parts[0], ctx.n_customers, ctx.n_partitions)
               and hi == first_code(parts[-1] + 1, ctx.n_customers, ctx.n_partitions))
    label = "customers %s-%s" % (format(lo, ","), format(hi - 1, ","))

    frames, no_fields = [], {}
    for plan in ctx.event_plans:
        df = ctx.reader.read(plan, parts, lo, hi, aligned)
        if df is None:
            continue
        # rows whose every field is empty make no event; count them
        if plan.staged:
            empty = df.select(~pl.any_horizontal(
                [pl.col(c).is_not_null() for c in plan.staged])).to_series().sum()
            no_fields[plan.ordinal] = int(empty)
        frames.append((plan, df))

    masters = []
    for plan in ctx.master_plans:
        df = ctx.reader.read(plan, parts, lo, hi, aligned)
        if df is not None:
            masters.append((plan, df))
    ctx.timings.add("read", time.perf_counter() - t0)
    return RangeWork(lo=lo, hi=hi, label=label, units=units, frames=frames,
                     masters=masters, no_fields=no_fields, slot=slot)


def _compute_stage(ctx: _Pass, work: RangeWork) -> Built:
    """The melt-diff-sort for one range, on the GPU when there is one."""
    ctx.counts["compute"] += 1
    _fail_point("compute", ctx.counts["compute"])
    t0 = time.perf_counter()
    long, where = None, "cpu"
    if work.frames:
        lf = _events_plan(work.frames, ctx.key_dtype, ctx.engine, ctx.planner, work.label)
        long, where = _run_step(lf, ctx.engine, ctx.planner, work.label, "events")
    work.frames = []          # the staged frames are no longer needed
    ctx.timings.add("compute", time.perf_counter() - t0)
    return Built(work=work, long=long, where=where)


def _write_stage(ctx: _Pass, built: Built) -> None:
    """Group into events, count, write; then the same customers' profiles."""
    ctx.counts["write"] += 1
    _fail_point("writer", ctx.counts["write"])
    work, stats, timings = built.work, ctx.stats, ctx.timings
    lo, hi = work.lo, work.hi
    if lo != ctx.written_to:
        raise RuntimeError(f"ranges out of order: got {lo}, expected {ctx.written_to}")
    for o, n in work.no_fields.items():
        stats.no_fields_by_table[o] = stats.no_fields_by_table.get(o, 0) + n

    per_customer = np.zeros(hi - lo, dtype=np.int64)
    long = built.long
    if long is not None:
        for a, b in _event_pieces(long):
            piece = long.slice(a, b - a)
            t0 = time.perf_counter()
            events, event_codes, ordinals = _to_events(piece, ctx.customer_ids,
                                                       ctx.names, ctx.sources)
            t1 = time.perf_counter()
            ctx.tally.add(piece, ordinals_per_pair=(piece.get_column("uid").to_numpy()
                                                    >> UID_SHIFT))
            t2 = time.perf_counter()
            ctx.events_out.add(events)
            t3 = time.perf_counter()
            stats.events_written += events.num_rows
            # every code in a range lies in [lo, hi): one bincount replaces
            # np.add.at and np.unique
            per_customer += np.bincount(event_codes - lo, minlength=hi - lo)
            for o, n in zip(*np.unique(ordinals, return_counts=True)):
                stats.events_by_table[int(o)] = stats.events_by_table.get(int(o), 0) + int(n)
            timings.add("to_events", t1 - t0)
            timings.add("tally", t2 - t1)
            timings.add("write_events", t3 - t2)
            del piece, events
        built.long = None
        del long
    ctx.events_per_customer[lo:hi] += per_customer

    t0 = time.perf_counter()
    event_codes = np.flatnonzero(per_customer).astype(np.int64) + lo
    for profiles in _profile_tables(work.masters, event_codes, ctx.customer_ids, ctx.now):
        ctx.profiles_out.add(profiles)
        stats.profiles_written += profiles.num_rows
    work.masters = []
    timings.add("profiles", time.perf_counter() - t0)
    stats.ranges += 1
    ctx.written_to = hi


def _learn(ctx: _Pass, work: RangeWork, peak: int, where: str,
           units_in_flight: int | None) -> None:
    t0 = time.perf_counter()
    ctx.planner.learn(work.lo, work.hi, peak, where, units_in_flight)
    stats = ctx.stats
    stats.peak_rss = max(stats.peak_rss, peak)
    if peak > ctx.budget.ram_cap:
        stats.over_cap += 1
        print("    %s went over the RAM cap (%.1f GB > %.1f GB); later ranges shrink"
              % (work.label, peak / 2**30, ctx.budget.ram_cap / 2**30))
    ctx.timings.add("learn", time.perf_counter() - t0)


def _run_serial(ctx: _Pass) -> None:
    """--pipeline-depth 1: read, compute, write, one range at a time."""
    lo = 0
    while lo < ctx.n_customers:
        with PeakMemory() as mem:
            work = _read_stage(ctx, lo, None)
            built = _compute_stage(ctx, work)
            _write_stage(ctx, built)
        _learn(ctx, work, mem.peak, built.where, None)
        lo = work.hi


def _put(q: queue.Queue, item, stop: threading.Event, timings: Timings, wait: str) -> None:
    t0 = time.perf_counter()
    while True:
        if stop.is_set():
            raise _Stopped()
        try:
            q.put(item, timeout=0.1)
            break
        except queue.Full:
            continue
    timings.add(wait, time.perf_counter() - t0)


def _get(q: queue.Queue, stop: threading.Event, timings: Timings, wait: str):
    t0 = time.perf_counter()
    while True:
        if stop.is_set():
            raise _Stopped()
        try:
            item = q.get(timeout=0.1)
            break
        except queue.Empty:
            continue
    timings.add(wait, time.perf_counter() - t0)
    return item


_DONE = object()


def _run_pipelined(ctx: _Pass, depth: int) -> None:
    """--pipeline-depth N > 1: reader thread -> main thread -> writer thread."""
    stop = threading.Event()
    failures: list[BaseException] = []
    to_compute: queue.Queue = queue.Queue(maxsize=max(depth - 1, 1))
    to_write: queue.Queue = queue.Queue(maxsize=max(depth - 1, 1))
    flight = _Flight(stop)

    def guarded(fn):
        def body():
            try:
                fn()
            except _Stopped:
                pass
            except BaseException as exc:  # noqa: BLE001 - recorded, re-raised by main
                failures.append(exc)
                stop.set()
        return body

    def reader():
        lo = 0
        while lo < ctx.n_customers:
            work = _read_stage(ctx, lo, flight)
            _put(to_compute, work, stop, ctx.timings, "wait_reader_put")
            lo = work.hi
        _put(to_compute, _DONE, stop, ctx.timings, "wait_reader_put")

    def writer():
        while True:
            built = _get(to_write, stop, ctx.timings, "wait_writer_get")
            if built is _DONE:
                return
            work = built.work
            try:
                _write_stage(ctx, built)
            finally:
                flight.release(work.slot, work.units)
            _learn(ctx, work, work.slot.peak, built.where, work.slot.units_in_flight)

    threads = [threading.Thread(target=guarded(reader), name="intake-reader", daemon=True),
               threading.Thread(target=guarded(writer), name="intake-writer", daemon=True)]
    for t in threads:
        t.start()
    try:
        while True:
            work = _get(to_compute, stop, ctx.timings, "wait_compute_get")
            if work is _DONE:
                _put(to_write, _DONE, stop, ctx.timings, "wait_compute_put")
                break
            built = _compute_stage(ctx, work)
            _put(to_write, built, stop, ctx.timings, "wait_compute_put")
    except _Stopped:
        pass
    except BaseException as exc:  # noqa: BLE001 - re-raised below, after the threads stop
        failures.append(exc)
        stop.set()
    finally:
        for t in threads:
            t.join()
        flight.close()
    if failures:
        raise failures[0]


def build(event_plans: list[TablePlan], master_plans: list[TablePlan],
          stage_dir: Path, customers: Customers, n_partitions: int,
          cost_by_code: np.ndarray, key_names: list[str], key_dtype,
          now: datetime, engine: Engine, budget: Budget,
          events_path: Path, profiles_path: Path,
          tally: FieldTally, depth: int = 1) -> BuildStats:
    """Run pass 2 over every customer range and write both contract files.

    ``depth`` is how many ranges may be in flight at once (read, built and
    written side by side); 1 runs everything in the main thread.
    """
    depth = max(int(depth), 1)
    stats = BuildStats(depth=depth)
    t_start = time.time()
    n_customers = customers.count

    # all ids together can pass 2 GB of text, so hold them with 64-bit offsets
    # and narrow each piece to the contract's plain strings as it is taken
    customer_ids = customers.ids.to_arrow().cast(pa.large_string())
    names = pa.array(key_names, pa.string())
    # source name by table ordinal; ordinal 0 is never used by an event table
    by_ordinal = [""] * (max([p.ordinal for p in event_plans], default=0) + 1)
    for p in event_plans:
        by_ordinal[p.ordinal] = p.tmap.source_name
    sources = pa.array(by_ordinal, pa.string())

    # find out once, up front, which steps the GPU can really run
    if engine.is_gpu:
        for step, (ok, detail) in probe_steps(engine).items():
            print("  gpu check     %-10s %s" % (step, "gpu" if ok else "cpu - " + detail))

    events_out = RowGroupWriter(events_path, EVENTS_SCHEMA)
    profiles_out = RowGroupWriter(profiles_path, PROFILES_SCHEMA)
    ctx = _Pass(event_plans=event_plans, master_plans=master_plans, n_customers=n_customers,
                n_partitions=n_partitions, key_dtype=key_dtype, now=now, engine=engine,
                budget=budget, customer_ids=customer_ids, names=names, sources=sources,
                planner=RangePlanner(cost_by_code, n_partitions, budget, engine, depth),
                reader=RangeReader(stage_dir, n_customers, n_partitions),
                events_out=events_out, profiles_out=profiles_out, tally=tally, stats=stats,
                events_per_customer=np.zeros(n_customers, dtype=np.int64), timings=Timings())
    try:
        if depth == 1:
            _run_serial(ctx)
        else:
            _run_pipelined(ctx, depth)
    finally:
        t0 = time.perf_counter()
        events_out.close()
        profiles_out.close()
        ctx.timings.add("write_events", time.perf_counter() - t0)

    stats.customers_with_events = int(np.count_nonzero(ctx.events_per_customer))
    tally.events_per_customer = ctx.events_per_customer
    stats.seconds = time.time() - t_start
    stats.timings = {k: round(v, 3) for k, v in sorted(ctx.timings.totals.items())}
    return stats
