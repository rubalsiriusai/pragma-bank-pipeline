# The raw data, and the business rules that hurt it

All numbers here come from `01_raw_columns.py` and `02_relevance_checks.py` run on
`data/raw` (10,000 customers, data from 2025-10-01 to 2028-09-30).

---

## 1. The big picture: 12 raw tables become 2 files

```
                       ┌──────────────────────┐
 customer_profile ───► │ profiles.parquet     │  one row per customer: "who they are"
                       └──────────────────────┘

 txn_event ─────┐  (+ merchant adds primary_mcc)
 product_event ─┼─ source = "transaction" ─┐
 product_snapshot┘                          │    ┌──────────────────────┐
 interaction_event ┐                        ├──► │ events.parquet       │  one row per event:
 session ──────────┼─ source = "app" ───────┤    │ user_id, ts, source, │  "what they did, when"
 customer_snapshot ┘                        │    │ fields {key: value}  │
 fraud_case ───────────────┐                │    └──────────────────────┘
 fraud_case_snapshot ──────┼ "communication"┘
 collections_case ─────────┤
 collections_case_snapshot ┘
```

The rules for this live in **[configs/intake_mapping.yaml](../configs/intake_mapping.yaml)**.
For every column, the mapping decides one of:

| role (in `raw_columns.csv`) | meaning |
|---|---|
| `ENTITY` | the customer id → `user_id` |
| `TIME` | when the event happened → `ts` |
| `FIELD` / `FIELD#` | goes into the event's `fields` map (`#` = the mapping calls it a number) |
| `PROFILE` | goes into the profile's `attributes` |
| `LIFELONG` | a milestone date in the profile (account opened, ...) |
| `KEY` | used only to join two tables; the model never sees it |
| `dropped` | thrown away |

---

## 2. The profile file: `customer_profile` (10,000 rows, 19 columns)

| used as | columns |
|---|---|
| attributes (13) | cust_segment, is_cust_stat_clr_y_n, home_currency, nationality_country_code, residence_country, residence_state, employment_status, occupation_category, income_band, kyc_status, kyc_risk_rating, preferred_contact_channel, marketing_consent |
| milestones (3) | relationship_open_date, acc_cre_ts, kyc_last_review_date |
| dropped (2) | customer_is_active, relationship_close_date (they **are** the churn answer) |

**Key point:** this table has **no date per row**. It is one snapshot, taken at the
end of the data (2028). Section 4, problem P1, explains why that matters.

## 3. The events file: 10 tables, 29.8M events

| table | source | rows | time column (`ts`) | fields kept | what one row is |
|---|---|---:|---|---:|---|
| interaction_event | app | 17.4M | event_time | 7 | one app click (LIST_VIEW, PAGE_VIEW, ...) |
| txn_event | transaction | 10.9M | record_available_timestamp | 25 + primary_mcc | one transaction record (authorisation, posting, ...) |
| session | app | 0.85M | session_start | 9 | one login session |
| product_event | transaction | 0.36M | event_date | 10 | statement issued, limit change, application step |
| product_snapshot | transaction | 0.29M → 0.25M | snapshot_date | 20 | the state of one account (balance, limit, delinquency) |
| customer_snapshot | app | 58k → 55k | snapshot_date | 15 | credit scores, product holdings, wealth band |
| fraud_case + snapshot | communication | 2.2k + 4.6k | alert_timestamp / snapshot_date | 4 + 6 | a fraud alert and how it develops |
| collections_case + snapshot | communication | 610 + 4.4k | case_open_timestamp / snapshot_date | 8 + 15 | a collections case and its actions |

Every column, with null %, distinct values and top values, is in
`output/raw_columns.csv`.

---

## 4. What I checked, and what I found

### SERIOUS: this makes the data misleading

**P1. The profile describes the customer as they are at the END, and the model sees
it when predicting the past.** *(check C5)*

pragmatiq cuts each customer's events at the label date (2027-10-01), so the model
cannot see the future. But profile **attributes** are never cut
([tokenizer.py:230](../pragmatiq/pragmatiq/data/tokenizer.py#L230): "Static profile
attributes are kept"). They are the 2028 values. The mapping already removed the two
obvious churn columns, but two others still carry the answer:

| profile value | customers | how many closed | churn_6m rate vs normal |
|---|---:|---:|---:|
| kyc_status = EXPIRED | 529 | **75.8%** | **11.5×** |
| kyc_status = UNDER_REVIEW | 60 | 13.3% | 6.7× |
| is_cust_stat_clr_y_n = N | 214 | – | 4.2× |
| kyc_status = COMPLETED | 9,156 | 3.9% | normal |

A customer's KYC "expires" mostly *because* they left: nobody renews KYC on a closed
account. So a churn probe will look better than it really is. default_12m and
fraud_12m showed no value at 3× or more, so they are not affected the same way.

→ **Status: applied.** Both columns are now dropped in the mapping. The full evidence,
including why `is_cust_stat_clr_y_n` is dropped as a precaution rather than as a proven
leak, is in [FEATURE_SELECTION.md](FEATURE_SELECTION.md).

→ *Options (original note):* drop `kyc_status` and `is_cust_stat_clr_y_n` from the profile (the
same reason `customer_is_active` was dropped), or get versions of them with a date
so they can be cut at the label date like events are.

### MEDIUM: the data is correct, but the model gets a worse view of it

**P2. The mapping's "numeric" list does not reach the model.** *(check C3)*
The mapping marks columns as numeric, but pragmatiq decides again by itself: fewer
than 256 different values means "category". So these amounts and counts become
unordered labels, and the model cannot tell that 3000 is more than 2500:
`credit_limit, old_limit, new_limit, promise_amount, writeoff_amount, recovery_amount,
total_arrangement_amount, days_delinquent, dpd_at_action, instalments_missed_count`.
Credit limit and days delinquent matter most for default.
→ *Fix:* list them under `force_numeric` in
[configs/pragmatiq_tokenizer.yaml](../configs/pragmatiq_tokenizer.yaml).

**P3. The same real-world thing is written several times.** *(checks C6, C7)*
- **Logins ×4:** each login is a `session` row **and** LOGIN_ATTEMPT, LOGIN_SUCCESS
  and LOGOUT clicks in `interaction_event`. That is 2.3M extra events.
- **Card purchases ×2:** an AUTHORIZATION and later a POSTING of the same purchase
  (same `link_reference`, same amount 97% of the time). Of the 10.9M txn rows,
  3.9M (36%) repeat another row.

About 6M of the 29.8M events (~21%) are repeats. That is noise and training time,
not wrong data. Be careful: authorisations that never post, such as declines, do
carry information.
→ *Option:* drop the login clicks from `interaction_event`, and drop an AUTHORIZATION
when a POSTING with the same amount follows.

**P4. Most of the history is app navigation.** *(check C7)*
58% of all events are clicks, mostly LIST_VIEW, DETAIL_VIEW, PAGE_VIEW,
FORM_FIELD_EDIT and NAV_BACK. Transactions are 37%. Fraud and collections are 0.04%.
This is a judgment call, not a bug: PRAGMA does use app events. But it is worth
testing whether the probes improve with fewer, more meaningful clicks.

### MINOR: wasted space, not wrong

**P5. Fields that are always the same value.** *(check C2)* Every transaction carries
`currency` (USD 99.5%), `fx_rate` (1.0 99.5%), `customer_country_code` (US 99%),
`posting_status` (POSTED 99.8%) and `is_fraud_flagged` (false 99.98%). That is 4.4 of
the 16.6 tokens in an average transaction event. Keep `is_fraud_flagged` (its rare
`true` matters); the others are candidates to drop.

**P6. Source names do not always match the table.** *(check C4)* Credit scores and
wealth (`customer_snapshot`) are labelled "app", and account balances
(`product_snapshot`) are labelled "transaction". This is cosmetic: it is under 3% of
each source.

**P7. One field name, two meanings.** *(check C8)* `event_type` is an app click in one
table and a statement/limit event in another. Likewise `case_status` (fraud vs
collections) and `instalment_amount` (loan vs collections arrangement). The source
token separates them only partly.

### CHECKED AND FINE: suspicions that turned out wrong

- **The 24-token cap per event cuts nothing.** The longest event is 22 tokens
  (check C1). I expected wide transactions to lose fields, but they do not.
- **No rows lost.** Every input row is either an event or a counted drop, with
  0 unexplained. The only drops are snapshot rows where nothing changed (39k).
- **`kyc_last_review_date` after the label date** (2,237 customers): this one is a
  milestone, and pragmatiq *does* cut milestones at the label date. No leak.
- **The 6,500-events-per-customer cap** is never reached (max is 6,395).
- **The dropped columns** (ids, hashes, posting/settlement times known only after the
  event) are the right call.

---

## 5. If you do only one thing

Fix **P1** first. It is the only finding that makes a result *wrong* rather than
*weaker*. After that, P2 is a two-line config change.
