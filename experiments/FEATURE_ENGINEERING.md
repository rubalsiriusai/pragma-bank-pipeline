# Data leaks and feature engineering

Numbers come from [05_feature_engineering.py](05_feature_engineering.py) (full output in
`output/05_feature_engineering.txt`). The label date is **2027-10-01**: every label asks
"what happens in the months *after* this date?", so the model may only use what was
known *before* it.

**The rule for every engineered feature:** compute it only from the event's own row,
or from the same customer's *earlier* rows. Never from later rows, and never from
the label.

---

## Part 0: look at the data first

The script starts by following **one real customer** (the first who has a credit
card, a fraud case and a collections case, so every table has rows) through all
12 raw tables. For each table it prints 5 rows with **every column**. The table is
printed sideways: each line is one column, each "row N" is one row. Next to each
column is its **role**, meaning what the mapping does with it (ENTITY, TIME, PROFILE,
LIFELONG, FIELD, FIELD#, KEY, dropped). Then it shows the same customer's
`profiles.parquet` row and their first 5 events of each source in `events.parquet`,
so you can see raw columns turn into profile attributes and event fields.

Things to spot in it:
- **txn_event rows 2 and 5** are the same purchase (link_reference `…0001`, amount
  49.41), first as AUTHORIZATION and then as POSTING. That is B3.
- **product_snapshot**: the first snapshot of each product carries every field. In
  `events.parquet`, later snapshots of the same product carry only what changed,
  which is why `credit_limit` disappears (B1).
- `open_date`, `close_date` and the other dates show **dropped**: they never reach the
  model (B2 turns `open_date` into an age instead).

The output is in `output/05_feature_engineering.txt`. It holds real values and is
git-ignored.

---

## Part A: leaks (future information reaching the model)

### Why profile columns can leak at all

`customer_profile` has **one row per customer and no date column**. The values are
the bank's state at the **end** of the data (2028-09). pragmatiq cuts *events* at
2027-10-01, but keeps profile *attributes* uncut. So the model reads a 2028 value
when it predicts 2027.

```
2025-10 ─────────── 2027-10-01 ─────── label window ─────── 2028-09
        events: cut here ▲                                     ▲ profile values come from HERE
```

That is harmless for things that never change (nationality). It is a leak for
things that change *because of* the outcome.

### A1. `kyc_status`: is the customer's identity check (KYC) up to date?

Raw rows look like this (illustrative values; the real rows are in
`output/05_feature_engineering.txt`, which stays out of git):

| customer_id | kyc_status | customer_is_active | relationship_close_date | kyc_last_review_date |
|---|---|---|---|---|
| CIN… | EXPIRED | false | 2023-08 | same day as the close |
| CIN… | EXPIRED | true | – | 2022 |

| kyc_status | customers | % closed (ever) | churn_6m rate | vs normal |
|---|---:|---:|---:|---:|
| COMPLETED | 9,156 | 3.9% | 0.64% | 0.8× |
| PENDING | 255 | 6.7% | 0% | 0× |
| **EXPIRED** | 529 | **75.8%** | **9.15%** | **11.5×** |
| UNDER_REVIEW | 60 | 13.3% | 5.36% | 6.7× |

**Why it leaks:** when an account closes, nobody renews its KYC, so it ends up
"EXPIRED". The 2028 value partly *records* that the customer left, and the model
is handed it as if it were known in 2027.

### A2. `is_cust_stat_clr_y_n`: is the customer's status "clear"?

The name means *"is customer status clear, Y or N"*. The bank doesn't document it,
so here is what the data says N goes with:

| | customers | KYC under review | KYC risk not LOW | had a collections case | closed |
|---|---:|---:|---:|---:|---:|
| **N** | 214 | 24.3% | 66.5% | 12.1% | 19.2% |
| **Y** | 9,786 | 0.1% | 12.9% | 5.6% | 7.6% |

52 of the 60 "KYC under review" customers are N. So **N means "the bank has an open
problem with this customer"**: a review, high risk, or arrears.

> **Update:** a timing test (in [FEATURE_SELECTION.md](FEATURE_SELECTION.md)) found that
> N predicts events *before* the label date about as strongly as events after it, and
> closing an account does not switch it to N. So it is more likely an honest risk marker
> than a leak. It is still dropped, as a precaution, because it cannot be shown to be clean.

**Why it leaks:** it has the same problem as `kyc_status`. It is the end-of-data
value, so the "problem" can have started *after* 2027-10-01, inside the window we
are trying to predict. The model then gets a hint about the outcome:

| label | N: rate | vs normal |
|---|---:|---:|
| churn_6m | 3.35% | **4.2×** |
| default_12m | 4.94% | **2.8×** |
| fraud_12m | 6.15% | 1.0× (no effect) |

### A3. But was EXPIRED maybe already true on the label date? (the honest case)

Partly, yes. Among EXPIRED customers who closed **after** the label date, 23 of 25 had
their last KYC review more than 3 years earlier (median 6.1 years). Their KYC was
probably already stale on 2027-10-01, which would make that part of the signal
honest. We can't separate honest from leaked, because the column has no date.

**Nothing honest is lost by dropping the column.** `kyc_last_review_date` is a *dated*
milestone that pragmatiq *does* cut at the label date. The model can still learn
"the last review was 6 years ago" from it, and that is the honest version of
"EXPIRED".

**→ Recommendation:** drop `kyc_status` and `is_cust_stat_clr_y_n` from the profile
in [intake_mapping.yaml](../configs/intake_mapping.yaml), for the same reason
`customer_is_active` is dropped. If the bank can supply them *with dates*, add
them back as snapshot events.

### A4. Scan of every other profile value

The only other values at 3× or more are `residence_state`, `nationality_country_code`,
`employment_status` and `occupation_category`. Each covers 26–201 customers with 2–14
positives. These are stable facts about a person, not consequences of leaving, so
small groups explain them. They are not leaks. Keep them.

### A5. Pretraining reads the future (to fix later)

The probe cuts history at 2027-10-01. **Pretraining doesn't cut anything.** It learns
from every event up to 2028-09-30, for the *same* customers the probe then scores.

| | |
|---|---:|
| events in events.parquet | 29,828,446 |
| dated on/after 2027-10-01 (pretraining reads them, the probe never does) | 8,165,886 (27.4%) |
| default_12m positives whose collections case (= the label) is in pretraining | 157 of 157 |
| fraud_12m positives whose fraud case (= the label) is in pretraining | 557 of 557 |

For default and fraud, the event that *defines* the label is in the pretraining data.
The model learns from the answer, then is asked to predict it, so the probe AUC is
optimistic. **Fix:** pretrain on history cut at 2027-10-01, or keep the probe
customers out of pretraining. That is the next topic, after feature engineering.

---

## Part B: feature engineering (things the model can't see well today)

### B1. Credit utilization = balance ÷ limit (the biggest win)

Utilization is the classic default signal, and it is strong here. On the last card
snapshot *before* the label date (so no leak):

| utilization | customers | default_12m rate | vs normal |
|---|---:|---:|---:|
| ≤ 10% | 2,720 | 1.29% | 0.5× |
| 10–30% | 1,450 | 2.34% | 1.0× |
| 30–50% | 670 | 4.03% | 1.7× |
| 70–90% | 202 | 8.42% | **3.5×** |
| > 90% | 75 | ~8% | **3.3×** |

**But the model almost never gets to see it.** `product_snapshot` is written
"changes only": a field is put in the event only if it changed since the last
snapshot. The balance changes every month, but the limit rarely does. So:

- only **5.9%** of balance events also carry `credit_limit`
- only **13.7%** even carry `product_type` (*which* product this balance belongs to)

The model sees "balance 1,045" with no limit and no product. On top of that,
`credit_limit` is tokenized as a category (B5), so it can't divide anyway.

**→ Engineer:** in `product_snapshot` events,
1. add a `utilization` field (= current_balance / credit_limit, for credit products);
2. always keep the context fields `product_type` and `credit_limit` even when
   unchanged, and drop only unchanged *measurements*.

### B2. Product age

`open_date` is dropped today (correctly as a raw date: near-unique values flood the
vocabulary). The age of a product *at the snapshot date* is useful and leak-free.
New products default 1.7× more often and churn about 2× more often in their first
year:

| newest product age | default_12m | churn_6m |
|---|---:|---:|
| ≤ 6 months | 1.7× | 1.8× |
| 6–12 months | 1.5× | 2.1× |
| > 5 years | 0.6× | 1.0× |

**→ Engineer:** a `product_age_days` field on `product_snapshot` events.
(`close_date` must stay dropped: it is only known later.)

### B3. Repeated events: about 5.1M events (17%) say nothing new

| what | events | keep or drop |
|---|---:|---|
| approved authorisation followed by a posting of the same amount | 2,751,756 | drop: the posting says it all |
| declined authorisations (never post) | 257,363 | **keep**: a sign of money stress or fraud |
| LOGIN_ATTEMPT / LOGIN_SUCCESS / LOGOUT clicks | 2,319,018 | drop: `session` already has one event per login (847,108) |

Fewer, more meaningful events means shorter sequences and faster training, and
each customer's 6,500-event window reaches further back.

### B4. Near-constant fields in transactions

| field | top value | % of filled rows |
|---|---|---:|
| is_fraud_flagged | False | 99.98 |
| posting_status | POSTED | 99.77 |
| currency | USD | 99.36 |
| fx_rate | 1.0 | 99.36 |
| customer_country_code | US | 99.15 |

Each costs a token on almost every transaction and says almost nothing.
**→ Drop** `currency`, `fx_rate`, `customer_country_code` and `posting_status`, or write
them only when they are *not* the usual value. **Keep** `is_fraud_flagged`: its rare
`true` is the signal.

### B5. Numbers the tokenizer turns into categories

pragmatiq treats a number with fewer than 256 distinct values as a category, so it
can't tell that 3,000 > 2,500. Affected: `credit_limit, days_delinquent, old_limit,
new_limit, case_open_dpd, dpd_at_action, instalments_missed_count,
number_of_instalments, tenor_days, promise_amount, recovery_amount, writeoff_amount,
total_arrangement_amount`.
**→ List them under `force_numeric`** in [pragmatiq_tokenizer.yaml](../configs/pragmatiq_tokenizer.yaml).

---

## Summary: what to change, in order

| # | change | where | why |
|---|---|---|---|
| 1 | drop `kyc_status`, `is_cust_stat_clr_y_n` from the profile | intake_mapping.yaml | leak (A1–A3) |
| 2 | `force_numeric` for the 13 fields | pragmatiq_tokenizer.yaml | amounts become ordered (B5) |
| 3 | always carry `product_type` + `credit_limit`, add `utilization` | intake (snapshot emit) | strongest default signal (B1) |
| 4 | add `product_age_days` | intake (derived field) | new-product risk (B2) |
| 5 | drop approved auths that post, and login clicks | intake (dedup rule) | −17% events (B3) |
| 6 | drop near-constant txn fields | intake_mapping.yaml | fewer wasted tokens (B4) |
| later | cut pretraining history at the label date | pragmatiq pretrain | leak (A5) |

Items 1, 2 and 6 are config edits. Items 3–5 need a small "derived fields" step in
intake, because the mapping can only include or drop columns today, not compute new
ones.
