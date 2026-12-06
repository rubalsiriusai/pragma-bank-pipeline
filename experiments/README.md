# experiments/ — understanding the raw data

This folder is for one job only: understanding the **raw bank data** and what our
pipeline does to it on the way to `events.parquet` and `profiles.parquet`. Nothing
here changes the pipeline.

| File | What it answers | Run time |
|---|---|---|
| [FINDINGS.md](FINDINGS.md) | **Start here.** The data explained in plain words, and the business rules that hurt it | – |
| [01_raw_columns.py](01_raw_columns.py) | Every column of every raw table: what it holds, and what the mapping does with it | ~1 min |
| [02_relevance_checks.py](02_relevance_checks.py) | Eight checks, each testing one suspicion with a number | ~3 min |
| [03_token_lengths.py](03_token_lengths.py) | How many tokens every event and every profile really has, with no caps | ~2 min |
| [04_processed_tables.py](04_processed_tables.py) | What each **processed** table holds (events, profiles, labels, tokenizer, shards, one customer decoded), then which field values could be stored better | ~15 s |
| [05_feature_engineering.py](05_feature_engineering.py) | **Look at the data**: one customer through all 12 raw tables (5 rows, every column, with its role), then their profile and events after intake. **Leaks** (kyc_status, is_cust_stat_clr_y_n, pretraining reads the future) and **features worth engineering** (utilization, product age, repeats, constant fields, numbers as codes). Explained in [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md) | ~15 s |
| [06_profile_leak_checks.py](06_profile_leak_checks.py) | Do `kyc_status` and `is_cust_stat_clr_y_n` leak the labels? Timing tests against dated tables. Decision written up in [FEATURE_SELECTION.md](FEATURE_SELECTION.md) | ~10 s |
| [FEATURE_SELECTION.md](FEATURE_SELECTION.md) | **For review:** which profile columns were removed and why, with all the stats | – |
| `output/` | What the scripts print (git-ignored: it holds real customer values) | – |

Run from the repo root:

```bash
.venv/Scripts/python experiments/01_raw_columns.py        # -> output/raw_columns.csv (open in Excel)
.venv/Scripts/python experiments/02_relevance_checks.py > experiments/output/02_relevance_checks.txt
```

Both read `data/raw/`, `data/processed/` (intake output and labels),
`configs/intake_mapping.yaml`, and the fitted tokenizer in `outputs/pragmatiq/tok/`.
