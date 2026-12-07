# Intake benchmark: CPU vs GPU, serial vs parallel (2026-12-07)

Benchmark of `fluxtra-intake` on the GPU VM (4 cores, 15.4 GB RAM, NVIDIA A10G 23 GB) at commit `27cf2ce`,
run with `scripts/bench_intake.sh` on 10,000 customers / 29.8 M events (`--now 2028-10-13`).

## Results

| Run | Flags | Time |
|---|---|---|
| cpu_serial | `--device cpu --workers 1 --pipeline-depth 1` | 183 s |
| cpu_parallel | `--device cpu --workers auto --pipeline-depth 3` | 143 s |
| gpu_serial | `--device cuda --workers 1 --pipeline-depth 1` | 157 s |
| **gpu_parallel** | `--device cuda --workers auto --pipeline-depth 3` | **111 s** |

- **gpu_parallel is fastest**: 1.66x vs cpu_serial, 1.29x vs cpu_parallel.
- The GPU mainly speeds up pass 2 `compute` (2.4x serial, 1.95x parallel). The biggest cost is still
  `write_events` (59-86 s of each run).
- Going parallel slows the `read` and `tally` steps on CPU (0.58x, 0.51x). With 4 workers they compete for the 4 cores.
- gpu_parallel used the least pass-2 RAM (3.7 GB vs 5.0-7.7 GB).

## Are the outputs the same?

Yes. Every run wrote byte-identical files:

| File | SHA-256 | Size |
|---|---|---|
| `events.parquet` (all 4 runs) | `58393213fd4ef235bd9d85df74ea3ab07d647e534d6254b9db1ca8d2350072d8` | 515,571,074 bytes |
| `profiles.parquet` (all 4 runs) | `2b45b190c5de3e75e986102c5e3fb2e37c1e90e6d2c3cac0818d5b5391e09bcb` | |

To check yourself: `sha256sum outputs/intake_bench/*/events.parquet`. If every line shows the same hash, the files are identical.
Identical hashes only show the runs agree with each other. Correctness comes from the validation below.

## Is the output correct?

`scripts/validate_outputs.py` checked gpu_parallel against the raw tables: **21/21 checks passed**.
The 3 label checks are skipped with `--no-labels` because intake output has no labels.
- contract: schema, no nulls, only contract sources, sorted, each user's rows contiguous (9,585 users, 29,828,446 events)
- reconciliation: events per source equal the raw counts (app 18,316,026 / communication 11,781 / transaction 11,500,639)
- value round-trip: 30/30 random raw rows found exactly, for each of 6 tables
- profiles: 10,000 profiles = 10,000 raw customers, leakage columns absent, 30/30 sampled customers equal raw
- time: event time range equals raw, nothing after the intake clock

The first validation attempt crashed. That was a bug in the validation script, not the pipeline: it read the map columns
(`events.fields`, `profiles.attributes`) as dicts, but polars returns them as a list of `{key, value}`.
Fixed in `d6fb6bf`.

Re-run validation:
```
python scripts/validate_outputs.py --raw data/raw --processed outputs/intake_bench/gpu_parallel --now 2028-10-13 --no-labels
```

## Raw output

### Validation (after the fix)
```

1. contract, every row (streaming)
  [PASS] events: schema matches the contract
  [PASS] events: no null user_id / ts / source  - 0 nulls
  [PASS] events: only contract sources  - app, communication, transaction
  [PASS] events: sorted by user_id  - 0 out of order
  [PASS] events: sorted by ts within each user  - 0 out of order
  [PASS] events: each user's rows are contiguous  - 9,585 users, 29,828,446 events

2. reconciliation: events per source recounted from raw
  [PASS] source 'app': events == recomputed from raw  - events 18,316,026 vs raw 18,316,026
  [PASS] source 'communication': events == recomputed from raw  - events 11,781 vs raw 11,781
  [PASS] source 'transaction': events == recomputed from raw  - events 11,500,639 vs raw 11,500,639

3 + 4. value round-trip: 30 random raw rows per table
  [PASS] txn_event: raw row found with identical fields (incl. merchant enrichment)  - 30/30
  [PASS] product_event: raw row found with identical fields  - 30/30
  [PASS] session: raw row found with identical fields  - 30/30
  [PASS] interaction_event: raw row found with identical fields  - 30/30
  [PASS] fraud_case: raw row found with identical fields  - 30/30
  [PASS] collections_case: raw row found with identical fields  - 30/30

5. profiles
  [PASS] profiles: schema matches the contract
  [PASS] profiles: one row per customer, same ids as the raw master table  - 10,000 profiles vs 10,000 raw customers
  [PASS] profiles: dropped (leakage) columns are absent  - absent: customer_is_active, relationship_close_date, kyc_status, is_cust_stat_clr_y_n
  [PASS] profiles: 30 sampled customers - attributes and lifelong dates equal raw  - 30/30 identical

6. time sanity
  [PASS] events: earliest/latest ts equal the raw tables' time range  - events 2025-06-19 08:48:21.093496 .. 2028-10-12 16:36:10.808081; raw 2025-06-19 08:48:21.093496 .. 2028-10-12 16:36:10.808081
  [PASS] events: nothing after the intake clock  - clock 2028-10-13

7. labels

21/21 checks passed
```

### Benchmark summary (`outputs/intake_bench/summary.txt`; ends with the first, crashed validation)
```

=== [2026-12-07 06:08:03] machine ===
commit: 27cf2ce
cores:  4
NVIDIA A10G, 23028 MiB, 595.112.07

=== [2026-12-07 06:08:03] gpu check (fluxtra-intake doctor) ===

  engine        cuda  (cudf-polars)
  gpu           NVIDIA A10G
  reason        CUDA device and cudf-polars both present
  ram           15.4 GB total, 13.3 GB free  (/proc/meminfo)
  ram cap       11.4 GB  (85% of free)
  gpu memory    22.5 GB total, 22.1 GB free
  gpu cap       18.8 GB  (85% of free)
  cpu cores     4
  disk          35.3 GB free at <repo>/
  python        3.12.16
  polars        1.44.2
  pyarrow       26.0.1
  cudf-polars   26.10.02

  gpu self-test PASSED - events step: gpu; snapshots step: gpu

=== [2026-12-07 06:08:04] cpu_serial: --device cpu --workers 1 --pipeline-depth 1 ===
cpu_serial finished in 183 s (log: outputs/intake_bench/cpu_serial.log)

=== [2026-12-07 06:11:07] cpu_parallel: --device cpu --workers auto --pipeline-depth 3 ===
cpu_parallel finished in 143 s (log: outputs/intake_bench/cpu_parallel.log)

=== [2026-12-07 06:13:30] gpu_serial: --device cuda --workers 1 --pipeline-depth 1 ===
gpu_serial finished in 157 s (log: outputs/intake_bench/gpu_serial.log)

=== [2026-12-07 06:16:07] gpu_parallel: --device cuda --workers auto --pipeline-depth 3 ===
gpu_parallel finished in 111 s (log: outputs/intake_bench/gpu_parallel.log)

=== [2026-12-07 06:17:58] parallel gain on CPU: cpu_serial -> cpu_parallel ===
events.parquet     identical   58393213fd4ef235…  58393213fd4ef235…
profiles.parquet   identical   2b45b190c5de3e75…  2b45b190c5de3e75…
before: {'workers': 1, 'depth': 1, 'gpu_steps': 0, 'cpu_steps': 30, 'ranges': 15}
after:  {'workers': 4, 'depth': 3, 'gpu_steps': 0, 'cpu_steps': 46, 'ranges': 23}

(per-table pass 1 rows hidden: the runs used different --workers, so only the pass 1 wall time compares)

part                                     before s    after s  speed-up
total                                       182.1      141.4     1.29x
pass 1 (wall)                                24.1       17.0     1.41x
pass 2 (wall)                               156.5      122.8     1.27x
  pass 2 read                                11.7       20.2     0.58x
  pass 2 compute                             29.8       35.9     0.83x
  pass 2 to_events                            9.1        7.9     1.16x
  pass 2 tally                               17.2       33.8     0.51x
  pass 2 write_events                        85.8       78.0     1.10x
  pass 2 profiles                             0.1        0.1     0.74x
peak RAM GB                                   5.0        7.7          
peak RAM GB (pass 1, all workers)               –        7.9          

=== [2026-12-07 06:18:05] CPU vs GPU (both serial): cpu_serial -> gpu_serial ===
events.parquet     identical   58393213fd4ef235…  58393213fd4ef235…
profiles.parquet   identical   2b45b190c5de3e75…  2b45b190c5de3e75…
before: {'workers': 1, 'depth': 1, 'gpu_steps': 0, 'cpu_steps': 30, 'ranges': 15}
after:  {'workers': 1, 'depth': 1, 'gpu_steps': 52, 'cpu_steps': 0, 'ranges': 26}

part                                     before s    after s  speed-up
total                                       182.1      155.3     1.17x
pass 1 (wall)                                24.1       23.3     1.03x
  pass 1 customer_profile                     0.1        0.1     1.00x
  pass 1 txn_event                           13.8       12.7     1.09x
  pass 1 product_snapshot                     0.4        0.3     1.30x
  pass 1 product_event                        0.2        0.2     0.88x
  pass 1 session                              0.5        0.5     0.92x
  pass 1 interaction_event                    8.8        9.2     0.96x
  pass 1 customer_snapshot                    0.1        0.1     1.25x
  pass 1 fraud_case                           0.0        0.0     1.00x
  pass 1 fraud_case_snapshot                  0.1        0.0     1.67x
  pass 1 collections_case                     0.0        0.0     0.75x
  pass 1 collections_case_snapshot            0.1        0.1     1.00x
pass 2 (wall)                               156.5      130.5     1.20x
  pass 2 read                                11.7       12.2     0.96x
  pass 2 compute                             29.8       12.5     2.38x
  pass 2 to_events                            9.1       10.4     0.87x
  pass 2 tally                               17.2       18.0     0.95x
  pass 2 write_events                        85.8       74.0     1.16x
  pass 2 profiles                             0.1        0.1     0.65x
peak RAM GB                                   5.0        5.0          

=== [2026-12-07 06:18:10] parallel gain on GPU: gpu_serial -> gpu_parallel ===
events.parquet     identical   58393213fd4ef235…  58393213fd4ef235…
profiles.parquet   identical   2b45b190c5de3e75…  2b45b190c5de3e75…
before: {'workers': 1, 'depth': 1, 'gpu_steps': 52, 'cpu_steps': 0, 'ranges': 26}
after:  {'workers': 4, 'depth': 3, 'gpu_steps': 86, 'cpu_steps': 0, 'ranges': 43}

(per-table pass 1 rows hidden: the runs used different --workers, so only the pass 1 wall time compares)

part                                     before s    after s  speed-up
total                                       155.3      109.8     1.41x
pass 1 (wall)                                23.3       18.5     1.26x
pass 2 (wall)                               130.5       89.8     1.45x
  pass 2 read                                12.2       17.4     0.70x
  pass 2 compute                             12.5       18.4     0.68x
  pass 2 to_events                           10.4        6.3     1.66x
  pass 2 tally                               18.0       21.5     0.84x
  pass 2 write_events                        74.0       58.6     1.26x
  pass 2 profiles                             0.1        0.2     0.68x
peak RAM GB                                   5.0        3.7          
peak RAM GB (pass 1, all workers)               –        8.4          

=== [2026-12-07 06:18:11] old way vs best: cpu_serial -> gpu_parallel ===
events.parquet     identical   58393213fd4ef235…  58393213fd4ef235…
profiles.parquet   identical   2b45b190c5de3e75…  2b45b190c5de3e75…
before: {'workers': 1, 'depth': 1, 'gpu_steps': 0, 'cpu_steps': 30, 'ranges': 15}
after:  {'workers': 4, 'depth': 3, 'gpu_steps': 86, 'cpu_steps': 0, 'ranges': 43}

(per-table pass 1 rows hidden: the runs used different --workers, so only the pass 1 wall time compares)

part                                     before s    after s  speed-up
total                                       182.1      109.8     1.66x
pass 1 (wall)                                24.1       18.5     1.30x
pass 2 (wall)                               156.5       89.8     1.74x
  pass 2 read                                11.7       17.4     0.67x
  pass 2 compute                             29.8       18.4     1.62x
  pass 2 to_events                            9.1        6.3     1.46x
  pass 2 tally                               17.2       21.5     0.80x
  pass 2 write_events                        85.8       58.6     1.47x
  pass 2 profiles                             0.1        0.2     0.44x
peak RAM GB                                   5.0        3.7          
peak RAM GB (pass 1, all workers)               –        8.4          

=== [2026-12-07 06:18:11] CPU vs GPU (both parallel): cpu_parallel -> gpu_parallel ===
events.parquet     identical   58393213fd4ef235…  58393213fd4ef235…
profiles.parquet   identical   2b45b190c5de3e75…  2b45b190c5de3e75…
before: {'workers': 4, 'depth': 3, 'gpu_steps': 0, 'cpu_steps': 46, 'ranges': 23}
after:  {'workers': 4, 'depth': 3, 'gpu_steps': 86, 'cpu_steps': 0, 'ranges': 43}

part                                     before s    after s  speed-up
total                                       141.4      109.8     1.29x
pass 1 (wall)                                17.0       18.5     0.92x
  pass 1 customer_profile                    15.0       17.3     0.87x
  pass 1 txn_event                           16.9       18.3     0.92x
  pass 1 product_snapshot                    14.9       17.2     0.87x
  pass 1 product_event                       13.9       16.3     0.86x
  pass 1 session                             14.9       17.0     0.87x
  pass 1 interaction_event                    5.7        6.2     0.91x
  pass 1 customer_snapshot                   15.1       17.2     0.88x
  pass 1 fraud_case                          15.1       17.3     0.87x
  pass 1 fraud_case_snapshot                 15.1       17.3     0.87x
  pass 1 collections_case                    15.2       17.4     0.87x
  pass 1 collections_case_snapshot           15.1       17.3     0.87x
pass 2 (wall)                               122.8       89.8     1.37x
  pass 2 read                                20.2       17.4     1.16x
  pass 2 compute                             35.9       18.4     1.95x
  pass 2 to_events                            7.9        6.3     1.26x
  pass 2 tally                               33.8       21.5     1.57x
  pass 2 write_events                        78.0       58.6     1.33x
  pass 2 profiles                             0.1        0.2     0.59x
peak RAM GB                                   7.7        3.7          
peak RAM GB (pass 1, all workers)             7.9        8.4          

=== [2026-12-07 06:18:12] validate gpu_parallel against the raw tables (24 checks) ===

1. contract, every row (streaming)
  [PASS] events: schema matches the contract
  [PASS] events: no null user_id / ts / source  - 0 nulls
  [PASS] events: only contract sources  - app, communication, transaction
  [PASS] events: sorted by user_id  - 0 out of order
  [PASS] events: sorted by ts within each user  - 0 out of order
  [PASS] events: each user's rows are contiguous  - 9,585 users, 29,828,446 events

2. reconciliation: events per source recounted from raw
  [PASS] source 'app': events == recomputed from raw  - events 18,316,026 vs raw 18,316,026
  [PASS] source 'communication': events == recomputed from raw  - events 11,781 vs raw 11,781
  [PASS] source 'transaction': events == recomputed from raw  - events 11,500,639 vs raw 11,500,639

3 + 4. value round-trip: 30 random raw rows per table
Traceback (most recent call last):
  File "<repo>/scripts/validate_outputs.py", line 301, in <module>
    sys.exit(main())
             ^^^^^^
  File "<repo>/scripts/validate_outputs.py", line 263, in main
    ok, total, problems = round_trip(mapping, events, table, args.samples, args.seed)
                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<repo>/scripts/validate_outputs.py", line 170, in round_trip
    got = [{k: v for k, v in c.items() if v is not None} for c in cands]  # polars: map -> dict
                             ^^^^^^^
AttributeError: 'list' object has no attribute 'items'
```
