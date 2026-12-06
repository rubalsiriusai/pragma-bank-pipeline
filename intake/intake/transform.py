"""The heavy lifting: client tables in, events.parquet and profiles.parquet out.

The shape of the work, in order:

  0. plan     measure the machine, read the table footers, number every
              customer (sorted ids -> codes), pick how many partitions to cut
  1. stage    read each table in bounded batches, clean each row, count every
              drop, and write the rows to customer partitions on disk
  2. build    one customer range at a time: melt, diff snapshots, sort, group
              into events and profiles, append to the two output files

Every row that comes in is accounted for at the end: it became an event, or
it was dropped for a named reason. The counts are checked to add up.

A run keeps its staged work in a work folder. If it dies, `--resume` picks up
from the last fully staged table instead of starting over.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

from . import build as _build
from .customers import Customers, build_customers
from .engine import Engine
from .mapping import Mapping, MappingError
from .report import FieldTally, build_report, write_report
from .resources import GIB, Budget, disk_free, make_budget, measure, raise_open_file_limit
from .shapes import MARKER_KEY, field_columns, output_keys
from .stage import (FUTURE, NO_CUSTOMER, NO_PARENT, NO_TIME, TablePlan, TableStage,
                    fail_point_pass1, load_chunk, load_table, move_into_place,
                    partitions_for, remove_tree, save_table, stage_chunk, stage_into,
                    worker_init)
from .tables import TableFiles, chunk_table, open_table

# bump when the staged format changes, so an old work folder is never reused
# (3: partition files carry a chunk number, part-PPPPP-cCCC.arrows)
STAGE_FORMAT = 3

# a pass-1 chunk is at least this many rows: smaller ones cost more in
# process start-up and per-file overhead than they save
MIN_CHUNK_ROWS = 2_000_000

# what one pass-1 worker process needs before it reads a row (Python, Polars,
# Arrow and the customer table), plus the least batch room worth having
WORKER_BASE_BYTES = 300 << 20
WORKER_MIN_ROOM = 64 << 20

# drop reasons in a fixed order, so the report does not depend on which
# chunk or batch happened to meet a reason first
DROP_ORDER = [NO_CUSTOMER, NO_PARENT, NO_TIME, FUTURE]

# re-exported for callers that used to import them from here
EVENTS_SCHEMA = _build.EVENTS_SCHEMA
PROFILES_SCHEMA = _build.PROFILES_SCHEMA

# batch size for small reads: customer ids, lookups, dimensions
SMALL_READ_ROWS = 262_144

# the file that marks a folder as intake's own work folder, safe to delete
WORK_MARKER = ".fluxtra-intake-work"
WORK_MARKER_TEXT = "fluxtra-intake work folder - safe to delete"

# free disk wanted, as multiples of the source size: plan on 5x, refuse under 2x
DISK_PLAN = 5
DISK_REFUSE = 2

EMPTY_FIELDS = "every field empty"
UNCHANGED = "unchanged since the previous snapshot"


@dataclass
class Stats:
    """What happened, in enough detail for the reconciliation report."""

    rows_read: dict[str, int] = field(default_factory=dict)        # event tables
    master_rows: dict[str, int] = field(default_factory=dict)      # entity_master tables
    events_by_table: dict[str, int] = field(default_factory=dict)
    dropped: dict[str, dict[str, int]] = field(default_factory=dict)
    events_written: int = 0
    profiles_written: int = 0
    customers: int = 0
    partitions: int = 0
    ranges: int = 0
    gpu_steps: int = 0
    cpu_steps: int = 0
    peak_rss: int = 0
    seconds: float = 0.0
    reconciliation: dict[str, dict] = field(default_factory=dict)

    timings: dict = field(default_factory=dict)

    def drop(self, table: str, reason: str, n: int) -> None:
        if n:
            per = self.dropped.setdefault(table, {})
            per[reason] = per.get(reason, 0) + n


def _ordered_drops(dropped: dict[str, int]) -> list[tuple[str, int]]:
    """Drop reasons in DROP_ORDER, any others after them by name."""
    rank = {r: i for i, r in enumerate(DROP_ORDER)}
    return sorted(dropped.items(), key=lambda kv: (rank.get(kv[0], len(rank)), kv[0]))


# ---------------------------------------------------------------- pass 1 in parallel

def _spawn_safe() -> bool:
    """True when ``spawn`` workers can re-import this process's ``__main__``.

    Works for a real script, ``python -m``, and console-script entry points
    (the fluxtra-intake command); not for ``python -c``, stdin or a notebook,
    where pass 1 then runs in this process instead.
    (Same check as pragmatiq/pragmatiq/data/parallel_tokenize.py.)
    """
    import __main__
    if getattr(__main__, "__spec__", None) is not None:
        return True
    main_file = getattr(__main__, "__file__", None)
    return isinstance(main_file, str) and Path(main_file).exists()


def _cpu_count() -> int:
    import os
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _min_chunk_rows() -> int:
    import os
    # test hook: tiny chunks on a tiny fixture, to exercise chunking
    return int(os.environ.get("FLUXTRA_INTAKE_MIN_CHUNK_ROWS", MIN_CHUNK_ROWS))


def plan_chunks(plans: list[TablePlan], workers: int) -> list[tuple[TablePlan, list[TableFiles]]]:
    """How each table is split for pass 1: contiguous, row-balanced chunks.

    k = min(workers, row groups, ceil(rows / MIN_CHUNK_ROWS)); small tables
    and tables whose files differ in schema stay whole.
    """
    import math
    out = []
    for p in plans:
        k = min(workers, max(math.ceil(p.table.rows / _min_chunk_rows()), 1))
        out.append((p, chunk_table(p.table, k)))
    return out


def resolve_workers(workers: int | str, budget: Budget, n_jobs: int) -> int:
    """--workers as a number: 'auto' = what the cores, the jobs and the RAM allow."""
    from .resources import process_rss
    if str(workers) != "auto":
        return max(int(workers), 1)
    room = max(budget.ram_cap - process_rss(), 0)
    by_ram = max(room // (WORKER_BASE_BYTES + WORKER_MIN_ROOM), 1)
    return int(max(min(_cpu_count(), n_jobs, by_ram), 1))


def _peak_total_rss(pids: list[int]) -> int:
    try:
        import psutil
    except ImportError:
        return 0
    total = 0
    for pid in pids:
        try:
            total += psutil.Process(pid).memory_info().rss
        except Exception:  # noqa: BLE001 - a worker may have just exited
            pass
    return total


def _stage_parallel(todo: list[TablePlan], workers: int, stage_dir: Path, work: Path,
                    mapping: Mapping, tables: dict[str, TableFiles], n_partitions: int,
                    now: datetime, budget: Budget,
                    on_done) -> dict:
    """Stage ``todo`` tables with a pool of worker processes.

    Each table is cut into chunks of consecutive row groups (plan_chunks); all
    chunks of all tables go into one pool, biggest first. When the last chunk
    of a table finishes, its counts are merged in chunk order and the table is
    saved and moved into place, so --resume keeps working table by table.
    ``on_done(plan, stage, rows_by_code, pairs_by_code)`` is called for each.
    """
    import multiprocessing as mp
    import os
    import threading
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from concurrent.futures.process import BrokenProcessPool

    from .resources import process_rss
    from .shapes import MAX_ROWS_PER_TABLE

    chunked = plan_chunks(todo, workers)
    jobs = []           # (rows, seq, plan, chunk index, chunk plan, tmp folder)
    seq = 0
    for plan, chunks in chunked:
        if plan.table.rows > MAX_ROWS_PER_TABLE:
            raise MappingError(f"{plan.name}: {plan.table.rows:,} rows is more than an event "
                               "id can number")
        tmp = stage_dir / (plan.name + ".tmp")
        remove_tree(tmp)
        tmp.mkdir(parents=True)
        for c, table in enumerate(chunks):
            seq += 1
            jobs.append((table.rows, seq, plan, c, dataclasses.replace(plan, table=table), tmp))
    jobs.sort(key=lambda j: (-j[0], j[1]))           # biggest first; ties in plan order
    n_chunks = {plan.name: len(chunks) for plan, chunks in chunked}
    workers = min(workers, len(jobs))

    # each worker gets an equal share of what the parent leaves free
    share = max((budget.ram_cap - process_rss()) // workers, WORKER_BASE_BYTES)
    wbudget = dataclasses.replace(budget, ram_cap=int(share), gpu_cap=0)
    threads = max(_cpu_count() // workers, 1)
    print("    %d worker processes, %d chunks, %.1f GB RAM each, %d threads each"
          % (workers, len(jobs), share / GIB, threads))

    customers_path = str(work / "customers.parquet")
    old_threads = os.environ.get("POLARS_MAX_THREADS")
    os.environ["POLARS_MAX_THREADS"] = str(threads)    # read by each worker at import
    pending: dict[str, dict[int, TableStage]] = {name: {} for name in n_chunks}
    started = {name: time.time() for name in n_chunks}
    peak = {"total": 0}
    stop_sampling = threading.Event()
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                               initializer=worker_init, initargs=(customers_path, threads))

    def sample():
        while not stop_sampling.wait(0.25):
            pids = [os.getpid()] + list(getattr(pool, "_processes", {}) or {})
            peak["total"] = max(peak["total"], _peak_total_rss(pids))

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    by_name = {plan.name: plan for plan, _ in chunked}
    try:
        futures = {pool.submit(stage_chunk, cplan, c, str(tmp), mapping, tables,
                               n_partitions, now, wbudget, s): (plan.name, c)
                   for _rows, s, plan, c, cplan, tmp in jobs}
        left = set(futures)
        while left:
            # wake on every finished chunk, so each table is saved (and safe
            # for --resume) the moment its last chunk is done; a failed chunk
            # raises from fut.result() and stops the pool in `finally`
            done, left = wait(left, return_when=FIRST_COMPLETED)
            for fut in sorted(done, key=lambda f: futures[f]):
                name, c, stage = fut.result()      # re-raises a worker's error here
                pending[name][c] = stage
                if len(pending[name]) < n_chunks[name]:
                    continue
                # the whole table is staged: merge in chunk order and save it
                plan = by_name[name]
                tmp = stage_dir / (name + ".tmp")
                total = TableStage(rows_read=plan.table.rows, chunks=n_chunks[name])
                rows_by_code = pairs_by_code = None
                for i in range(n_chunks[name]):
                    total.merge(pending[name][i])
                    r, pr = load_chunk(tmp, i)
                    rows_by_code = r if rows_by_code is None else rows_by_code + r
                    pairs_by_code = pr if pairs_by_code is None else pairs_by_code + pr
                    (tmp / f"chunk-{i:03d}.npz").unlink()
                total.seconds = time.time() - started[name]
                save_table(tmp, total, rows_by_code, pairs_by_code)
                final = stage_dir / name
                remove_tree(final)
                move_into_place(tmp, final)
                on_done(plan, total, rows_by_code, pairs_by_code)
    except BrokenProcessPool as exc:
        raise SystemExit("a pass-1 worker died (most likely out of memory); rerun with "
                         "fewer --workers and --resume to keep the tables already staged") \
            from exc
    finally:
        # stop everything still running: a failed chunk fails the run
        for proc in list((getattr(pool, "_processes", None) or {}).values()):
            if proc.is_alive():
                proc.terminate()
        pool.shutdown(wait=True, cancel_futures=True)
        stop_sampling.set()
        sampler.join()
        if old_threads is None:
            os.environ.pop("POLARS_MAX_THREADS", None)
        else:
            os.environ["POLARS_MAX_THREADS"] = old_threads
    return {"workers": workers, "chunks": len(jobs), "peak_total_rss": peak["total"]}


# ---------------------------------------------------------------- planning

def _enrichments(mapping: Mapping, tables: dict[str, TableFiles], target: str,
                 schema: dict) -> list[tuple]:
    """Dimension tables that add columns to ``target``, and which columns."""
    out = []
    for dim in mapping.by_shape("dimension"):
        if dim.action != "enrich" or dim.enrich_into != target:
            continue
        dim_schema = tables[dim.name].schema
        wanted = dim.fields.resolve(list(dim_schema), [dim.enrich_on])
        # the fact table's own column wins on a name clash
        added = [c for c in wanted if c not in schema]
        out.append((dim, added))
    return out


def plan_tables(mapping: Mapping, tables: dict[str, TableFiles]) -> tuple[
        list[TablePlan], list[TablePlan], list[str]]:
    """(event plans, master plans, key names in id order)."""
    event_plans, master_plans = [], []

    for tmap in mapping.active():
        if tmap.shape == "dimension":
            continue
        table = tables[tmap.name]
        dtypes = dict(table.schema)
        enrich = _enrichments(mapping, tables, tmap.name, dtypes)
        for dim, added in enrich:
            for c in added:
                dtypes[c] = tables[dim.name].schema[c]

        cols, skipped = field_columns(tmap, dtypes)
        keys = output_keys(tmap, cols)
        clash = sorted({k for k in keys if keys.count(k) > 1})
        if clash:
            raise MappingError(f"{tmap.name}: two columns would both become field "
                               f"{clash[0]!r}; check the rename map")

        if tmap.shape == "entity_master":
            lifelong = [c for c in tmap.lifelong if c in dtypes]
            master_plans.append(TablePlan(tmap=tmap, table=table, kind="master",
                                          ordinal=len(master_plans), fields=cols, keys=keys,
                                          dtypes=dtypes, lifelong=lifelong, enrich=enrich,
                                          skipped=skipped))
        else:
            event_plans.append(TablePlan(tmap=tmap, table=table, kind="event",
                                         ordinal=len(event_plans) + 1, fields=cols, keys=keys,
                                         dtypes=dtypes, enrich=enrich, skipped=skipped))

    # one dictionary of field names across every event table. Ids follow name
    # order, so sorting by id puts an event's fields in name order.
    names = set()
    for p in event_plans:
        names.update(p.keys if p.keys else [MARKER_KEY])
    key_names = sorted(names)
    index = {k: i for i, k in enumerate(key_names)}
    for p in event_plans:
        p.key_ids = [index[k] for k in (p.keys if p.keys else [MARKER_KEY])]
    return event_plans, master_plans, key_names


def estimate_cost(plans: list[TablePlan]) -> float:
    """Rows plus non-null field values, from footer statistics where we have them.

    Only used to choose the partition count before pass 1; the exact counts
    pass 1 produces drive everything after it.
    """
    from .tables import footer_stats
    total = 0.0
    for p in plans:
        stats = footer_stats(p.table)
        values = 0.0
        for c in p.fields + p.lifelong:
            nulls = stats.get(c).nulls if c in stats and stats.get(c) else None
            filled = (p.table.rows - nulls) if nulls is not None else p.table.rows * 0.5
            values += max(filled, 0)
        total += p.table.rows + values
    return total


# ---------------------------------------------------------------- the work folder

def fingerprint(mapping: Mapping, tables: dict[str, TableFiles], now: datetime) -> str:
    """Everything that decides the staged bytes. Same fingerprint, same staging.

    Every mapped table's files count, dimensions included: a changed lookup
    table changes the enriched values even though it is never staged itself.
    """
    doc = {
        "format": STAGE_FORMAT,
        "mapping": dataclasses.asdict(mapping),
        "now": now.isoformat(),
        "files": sorted([str(f), f.stat().st_size, f.stat().st_mtime_ns]
                        for t in tables.values() for f in t.files),
    }
    blob = json.dumps(doc, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()


def _is_ours(work: Path) -> bool:
    """True only for a folder carrying intake's own marker file."""
    marker = work / WORK_MARKER
    return marker.exists() and marker.read_text(encoding="utf-8").strip() == WORK_MARKER_TEXT


def _check_work_location(work: Path, out_dir: Path, source_dir: Path) -> None:
    """The work folder is deleted after a run, so it must not hold anything else.

    It may not be the output folder or contain it, and it may not overlap the
    source data in either direction.
    """
    w, o, s = work.resolve(), out_dir.resolve(), source_dir.resolve()
    if w == o or o.is_relative_to(w):
        raise SystemExit(f"--work-dir {work} would hold the output folder {out_dir}, and the "
                         f"work folder is deleted after the run; choose a separate folder")
    if w.is_relative_to(s) or s.is_relative_to(w):
        raise SystemExit(f"--work-dir {work} overlaps the source data {source_dir}; "
                         f"choose a separate folder")


def _open_work(work: Path, resume: bool) -> dict | None:
    """The previous run's manifest when resuming; otherwise a clean folder.

    Only a folder carrying intake's own marker file is ever deleted. A common
    file name such as manifest.json is not proof enough: a mistyped --work-dir
    must not be able to wipe someone's project.
    """
    manifest = work / "manifest.json"
    if resume and manifest.exists() and _is_ours(work):
        return json.loads(manifest.read_text(encoding="utf-8"))
    if resume:
        print("  nothing to resume in %s; starting fresh" % work)

    if work.exists() and any(work.iterdir()) and not _is_ours(work):
        raise SystemExit(f"work folder {work} is not empty and was not made by intake; "
                         f"choose an empty or new folder for --work-dir")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    (work / WORK_MARKER).write_text(WORK_MARKER_TEXT + "\n", encoding="utf-8")
    return None


def _check_disk(work: Path, out_dir: Path, plans: list[TablePlan]) -> None:
    """Refuse to start a run that cannot fit on disk; warn when it is tight.

    Staging holds every table once in text form - measured at about 3.4x the
    parquet source on the sample - and the output is about 1x again, so plan
    on 5x the source size free.
    """
    source = sum(f.stat().st_size for p in plans for f in p.table.files)
    free = min(disk_free(work), disk_free(out_dir))
    print("  disk          %.1f GB free, source tables %.1f GB on disk"
          % (free / GIB, source / GIB))
    if free < DISK_REFUSE * source:
        raise SystemExit(f"not enough disk: {free / GIB:.1f} GB free, and staging plus output "
                         f"need about {DISK_PLAN * source / GIB:.1f} GB. Point --work-dir at a "
                         f"bigger volume.")
    if free < DISK_PLAN * source:
        print("  warning: under %dx the source size is free (%.1f GB wanted); staging and "
              "output may not fit" % (DISK_PLAN, DISK_PLAN * source / GIB))


# ---------------------------------------------------------------- the pipeline

def run(mapping: Mapping, source_dir: str | Path, out_dir: str | Path,
        engine: Engine, now: datetime | None = None, budget: Budget | None = None,
        work_dir: str | Path | None = None, resume: bool = False,
        keep_work: bool = False, workers: int | str = 1,
        pipeline_depth: int = 1) -> Stats:
    """Turn one client's tables into events.parquet and profiles.parquet.

    ``now`` fixes the "future event" cutoff and the default profile as_of, so a
    run is reproducible rather than depending on the wall clock. ``budget``
    caps RAM and GPU memory; by default 85% of what is free. ``work_dir`` holds
    the staged partitions (default: a _work folder inside ``out_dir``).

    ``workers`` is how many processes stage tables in pass 1 (an int, or
    "auto"); ``pipeline_depth`` is how many customer ranges pass 2 keeps in
    flight (reading, building and writing side by side). The output files are
    byte-identical for every value of both.
    """
    source_dir, out_dir = Path(source_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else out_dir / "_work"
    stage_dir = work / "stage"
    t_start = time.time()
    stats = Stats()

    if budget is None:
        budget = make_budget(measure())
    file_limit = raise_open_file_limit()

    # ---- what is there, and what each table contributes
    names = [t.name for t in mapping.active()]
    tables = {name: open_table(source_dir, name) for name in names}
    event_plans, master_plans, key_names = plan_tables(mapping, tables)
    plans = master_plans + event_plans
    for p in plans:
        if p.skipped:
            print("  %s: skipping %s - nested or binary columns cannot be a text value"
                  % (p.name, ", ".join(p.skipped)))

    # ---- the work folder: resume it, or start it clean
    _check_work_location(work, out_dir, source_dir)
    previous = _open_work(work, resume)
    if previous is not None and now is None:
        now = datetime.fromisoformat(previous["now"])
    now = now or datetime.now(timezone.utc).replace(tzinfo=None)
    # everything in the data is naive UTC, so the clock must be too
    if now.tzinfo is not None:
        now = now.astimezone(timezone.utc).replace(tzinfo=None)
    print_fp = fingerprint(mapping, tables, now)
    if previous is not None and previous.get("fingerprint") != print_fp:
        print("  the data, mapping or clock changed since the saved run; starting fresh")
        previous = _open_work(work, resume=False)
    _check_disk(work, out_dir, plans)

    # ---- number the customers
    if previous is not None and (work / "customers.parquet").exists():
        customers = Customers(ids=pl.read_parquet(work / "customers.parquet").get_column("_id"))
    else:
        t0 = time.time()
        customers = build_customers(tables, mapping, SMALL_READ_ROWS)
        customers.ids.to_frame().write_parquet(work / "customers.parquet")
        print("  customers     %s  (%.1fs)" % (format(customers.count, ","), time.time() - t0))
    if customers.count == 0:
        raise SystemExit("no customer ids found in any mapped table; nothing to build")

    # ---- how finely to partition: about four partitions per pass-2 range
    if previous is not None:
        n_partitions = int(previous["partitions"])
    else:
        target = budget.room() * _build.RAM_SHARE / _build.START_RAM_BYTES
        n_partitions = partitions_for(estimate_cost(plans), target, customers.count, file_limit)
    stats.partitions = n_partitions
    manifest = {"fingerprint": print_fp, "now": now.isoformat(), "partitions": n_partitions,
                "format": STAGE_FORMAT}
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("  partitions    %d" % n_partitions)
    print("")

    # ---- pass 1: stage every table
    print("  pass 1: staging tables into customer partitions")
    t_pass1 = time.time()
    stage_dir.mkdir(parents=True, exist_ok=True)
    cost_by_code = np.zeros(customers.count, dtype=np.int64)
    results: dict[str, tuple] = {}
    todo = []
    for plan in plans:
        done = load_table(stage_dir / plan.name) if previous is not None else None
        if done is not None:
            results[plan.name] = done
            print("    %-28s reused from the saved run" % plan.name[:28])
        else:
            todo.append(plan)

    def finished(plan: TablePlan, stage: TableStage, rows_by_code, pairs_by_code) -> None:
        results[plan.name] = (stage, rows_by_code, pairs_by_code)
        dropped = sum(stage.dropped.values())
        print("    %-28s %12s rows  %8.1fs  peak %5.1f GB  dropped %s%s"
              % (plan.name[:28], format(stage.rows_read, ","), stage.seconds,
                 stage.peak_rss / GIB, format(dropped, ","),
                 "  (%d chunks)" % stage.chunks if stage.chunks > 1 else ""))

    n_workers = resolve_workers(workers, budget, sum(len(c) for _, c in plan_chunks(
        todo, _cpu_count()))) if todo else 1
    pool_info = {"workers": 1, "chunks": len(todo), "peak_total_rss": 0}
    if todo and n_workers > 1 and _spawn_safe():
        pool_info = _stage_parallel(todo, n_workers, stage_dir, work, mapping, tables,
                                    n_partitions, now, budget, finished)
    else:
        if todo and n_workers > 1:
            print("    (worker processes cannot start from here; staging in this process)")
        for seq, plan in enumerate(todo, start=1):
            fail_point_pass1(seq)
            finished(plan, *stage_into(plan, stage_dir / plan.name, mapping=mapping,
                                       tables=tables, customers=customers,
                                       n_partitions=n_partitions, now=now, budget=budget))
    pass1_seconds = time.time() - t_pass1

    # merge in the plan's own order, whatever order the tables finished in
    staged: dict[str, TableStage] = {}
    pass1_parts: dict[str, float] = {}
    for plan in plans:
        stage, rows_by_code, pairs_by_code = results[plan.name]
        plan.chunks = stage.chunks          # pass 2 reads c000..c{chunks-1}
        staged[plan.name] = stage
        cost_by_code += rows_by_code + pairs_by_code
        stats.peak_rss = max(stats.peak_rss, stage.peak_rss)
        for reason, n in _ordered_drops(stage.dropped):
            stats.drop(plan.name, reason, n)
        for part, s in stage.timings.items():
            pass1_parts[part] = pass1_parts.get(part, 0.0) + s
        if plan.kind == "event":
            stats.rows_read[plan.name] = stage.rows_read
        else:
            stats.master_rows[plan.name] = stage.rows_read
    print("    pass 1 took %.1fs (%d worker%s)" % (pass1_seconds, pool_info["workers"],
                                                  "s" if pool_info["workers"] > 1 else ""))

    # ---- pass 2: build the two files, one customer range at a time
    print("")
    print("  pass 2: building events and profiles")
    source_by_ordinal = [""] * (len(event_plans) + 1)
    for p in event_plans:
        source_by_ordinal[p.ordinal] = p.tmap.source_name
    tally = FieldTally(key_names, source_by_ordinal)
    key_dtype = pl.UInt16 if len(key_names) <= 65_535 else pl.UInt32

    events_tmp = out_dir / "events.parquet.tmp"
    profiles_tmp = out_dir / "profiles.parquet.tmp"
    try:
        built = _build.build(event_plans, master_plans, stage_dir, customers, n_partitions,
                             cost_by_code, key_names, key_dtype, now, engine, budget,
                             events_tmp, profiles_tmp, tally, depth=pipeline_depth)
    except BaseException:
        # a failed build leaves no half-written file behind; the staged work
        # stays, so --resume goes straight back to pass 2
        for tmp in (events_tmp, profiles_tmp):
            tmp.unlink(missing_ok=True)
        raise
    print("    pass 2 took %.1fs (%d ranges, pipeline depth %d)"
          % (built.seconds, built.ranges, built.depth))

    # only a finished run replaces the previous output
    move_into_place(events_tmp, out_dir / "events.parquet")
    move_into_place(profiles_tmp, out_dir / "profiles.parquet")

    stats.events_written = built.events_written
    stats.profiles_written = built.profiles_written
    stats.customers = built.profiles_written
    stats.ranges = built.ranges
    stats.gpu_steps = engine.runs["gpu"]
    stats.cpu_steps = engine.runs["cpu"]
    stats.peak_rss = max(stats.peak_rss, built.peak_rss)

    # ---- account for every row. Two checks, one per pass:
    #   pass 1: rows in  = dropped while staging + staged
    #   pass 2: staged   = all-empty rows + unchanged snapshot rows + events
    # anything left over is a row we lost, and it is reported loudly
    by_source: dict[str, int] = {}
    for p in event_plans:
        stage = staged[p.name]
        events = built.events_by_table.get(p.ordinal, 0)
        stats.events_by_table[p.name] = events
        by_source[p.tmap.source_name] = by_source.get(p.tmap.source_name, 0) + events

        lost_staging = stage.rows_read - sum(stage.dropped.values()) - stage.staged
        empty = built.no_fields_by_table.get(p.ordinal, 0)
        rest = stage.staged - empty - events
        stats.drop(p.name, EMPTY_FIELDS, empty)
        if p.is_snapshot and p.tmap.emit == "changes_only":
            # only a snapshot may lose rows here, and never a negative number
            stats.drop(p.name, UNCHANGED, max(rest, 0))
            lost_building = min(rest, 0)
        else:
            lost_building = rest

        stats.reconciliation[p.name] = {"rows_in": stage.rows_read, "events": events,
                                        "dropped": dict(stats.dropped.get(p.name, {})),
                                        "unexplained": lost_staging + lost_building}
    for p in master_plans:
        stage = staged[p.name]
        lost_staging = stage.rows_read - sum(stage.dropped.values()) - stage.staged
        stats.reconciliation[p.name] = {"rows_in": stage.rows_read, "events": 0,
                                        "profile_rows": stage.staged,
                                        "dropped": dict(stats.dropped.get(p.name, {})),
                                        "unexplained": lost_staging}

    bad = {n: r["unexplained"] for n, r in stats.reconciliation.items() if r["unexplained"]}
    if bad:
        print("  RECONCILIATION MISMATCH - rows not accounted for: %s" % bad)

    stats.seconds = time.time() - t_start
    numeric = {p.tmap.fields.rename.get(c, c) for p in event_plans for c in p.tmap.fields.numeric}
    resources = {"ram_cap_gb": round(budget.ram_cap / GIB, 2),
                 "gpu_cap_gb": round(budget.gpu_cap / GIB, 2),
                 "peak_rss_gb": round(stats.peak_rss / GIB, 2),
                 "partitions": n_partitions, "ranges": built.ranges,
                 "gpu_steps": stats.gpu_steps, "cpu_steps": stats.cpu_steps,
                 "ranges_over_cap": built.over_cap,
                 "gpu_off_for": dict(engine.disabled) or None,
                 "seconds": round(stats.seconds, 1)}
    # where the time went, for scripts/compare_intake_runs.py
    stats.timings = {
        "total": round(stats.seconds, 2),
        "pass1": {"wall": round(pass1_seconds, 2), "workers": pool_info["workers"],
                  "chunks": pool_info["chunks"],
                  "peak_total_rss_gb": round(pool_info["peak_total_rss"] / GIB, 2),
                  "parts": {k: round(v, 2) for k, v in sorted(pass1_parts.items())},
                  "by_table": {p.name: round(staged[p.name].seconds, 2) for p in plans}},
        "pass2": {"wall": round(built.seconds, 2), "depth": built.depth,
                  "ranges": built.ranges, "parts": built.timings},
    }
    resources["timings"] = stats.timings
    rep = build_report(tally, rows_in=sum(stats.rows_read.values()),
                       events_out=stats.events_written, profiles_out=stats.profiles_written,
                       by_source=by_source, numeric_keys=numeric,
                       reconciliation=stats.reconciliation, resources=resources)
    write_report(rep, out_dir)

    if not keep_work and _is_ours(work):
        shutil.rmtree(work, ignore_errors=True)
    return stats
