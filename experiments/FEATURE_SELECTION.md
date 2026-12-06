# Feature selection: two profile columns removed for label leakage

**Decision:** remove `kyc_status` and `is_cust_stat_clr_y_n` from the customer profile.

| | |
|---|---|
| Applied in | [configs/intake_mapping.yaml](../configs/intake_mapping.yaml) (`customer_profile → fields.drop`) |
| Evidence | [06_profile_leak_checks.py](06_profile_leak_checks.py) (every number below comes from it) |
| Takes effect | at the next intake run → tokenize → pretrain → probe |

| Column | Verdict | One-line reason |
|---|---|---|
| `kyc_status` | **Drop: proven leak** | Closing an account turns it to EXPIRED, so it records the churn outcome itself |
| `is_cust_stat_clr_y_n` | **Drop: precaution** | It probably isn't a leak, but we can't show its value was known on the prediction date |

---

## 1. Why profile columns need a separate check

- **Labels predict forward from 1 Oct 2027.** The three tasks are churn within 6 months, default (a collections case) within 12 months, and a fraud alert within 12 months.
- **Events are cut at that date.** The model never sees an event from after 1 Oct 2027.
- **The profile is not cut.** It is a single snapshot taken on **13 Oct 2028**, with no date on any value. The model therefore sees the customer as they were a year *after* the prediction date.

A profile value that changed after 1 Oct 2027 hands the model part of the answer. Probe results then look better than the model really is, and the gap would show up as soon as it ran on live data.

**Rule we apply:** a profile column stays only if we can show its value was already known on the prediction date. `customer_is_active` and `relationship_close_date` were removed under this rule earlier; they *are* the churn answer.

## 2. How we tested columns that have no date

Neither column has a date, so we compared each one with data that does have dates:

| Test | Question | What a leak looks like |
|---|---|---|
| **Closing** | When an account closes, does the column switch to its flagged value? | Closed customers are flagged far more often |
| **Before vs after** | Does the flag relate to dated events (closures, collections cases, fraud alerts) **before** the prediction date as strongly as **after** it? | A long-standing trait predicts both about equally. A value written by later events predicts "after" much more strongly |
| **Label lift** | How much more often does the flagged group hit each label, and how many customers is that based on? | A large lift resting on enough customers |

*Lift* = the flagged group's rate ÷ everyone else's rate. *p* = the chance of seeing a lift this large if there were no real link (Fisher's exact test); below 0.05 is conventionally treated as real.

---

## 3. `kyc_status`: drop, proven leak

KYC is the bank's identity check. Values: COMPLETED 9,156 · EXPIRED 529 · PENDING 255 · UNDER_REVIEW 60.

**Closing an account sets it to EXPIRED.** Once an account is closed, nobody renews its KYC.

| | customers | EXPIRED |
|---|---:|---:|
| account still open | 9,216 | 1.4% |
| account closed | 784 | **51.1%** |

**It hands the model the churn answer, and also a fraud "answer" the other way round:**

| Label | EXPIRED | everyone else | lift | p |
|---|---:|---:|---:|---:|
| churn_6m | 14 / 153 = **9.15%** | 0.65% | **14.0×** | 1e-11 |
| default_12m | 2 / 150 = 1.33% | 1.80% | 0.7× | 1 |
| fraud_12m | **0** / 153 = 0% | 6.18% | **0×** | 0.0001 |

EXPIRED customers have *no* fraud alerts at all, either before or after the prediction date. A closed account can't be defrauded. So the model would learn "EXPIRED means safe", which is a fact about the future too.

**It is written mostly by closures:**

| Dated event | EXPIRED | everyone else | lift |
|---|---:|---:|---:|
| account closed before 1 Oct 2027 | 71.1% | 2.65% | 26.8× |
| account closed after (open on the date) | 16.3% | 1.43% | 11.4× |

**How much rides on it:** 14 of the 73 churn positives (**19.2%**) are EXPIRED customers, flagged with a 14× lift. This is the column most able to inflate the churn result.

**What we keep:** part of the EXPIRED signal is honest. Of the 25 EXPIRED customers who closed *after* the prediction date, 23 had their last KYC review more than 3 years before closing (median 6.5 years). Their KYC was probably already stale on 1 Oct 2027. That honest part is still available through **`kyc_last_review_date`**, a *dated* milestone that the pipeline does cut at the prediction date. The model can still learn "last review was 6 years ago" without seeing the 2028 status.

## 4. `is_cust_stat_clr_y_n`: drop as a precaution

The name means "is customer status clear, Y/N". The bank doesn't document it. Values: Y 9,786 · N 214.

**What N means in practice:** 157 of the 214 N customers are either "KYC under review" or KYC risk MEDIUM/HIGH, and 52 of the 60 "under review" customers are N. N looks like the bank's marker for **"we have an open concern about this customer"**.

**The evidence points mostly towards honest:**

| Test | Result | Reading |
|---|---|---|
| Closing | N among open accounts 1.9%, among closed 5.2% | Closing does **not** switch it the way it switches KYC (51%) |
| Closed: before vs after | 2.5× before, 2.7× after | Close to equal, so it looks like a trait that already existed |
| Collections case: before vs after | 2.1× before, 2.5× after | Close to equal |
| Fraud alert | 0.6× before, 0.9× after | No link |

**Why we still drop it:**

1. **It can't be proven clean.** It is the 2028 value with no date. 29.7% of N customers had their last KYC review *after* the prediction date, compared with 22.8% of the rest. So some N flags may have been set inside the window we are predicting.
2. **It is built on other undated end-state columns.** Its two ingredients, KYC status and KYC risk rating, are themselves 2028 values. One of them, `kyc_status`, is the proven leak above.
3. **It does relate to the labels:**

   | Label | N | everyone else | lift | p |
   |---|---:|---:|---:|---:|
   | churn_6m | 6 / 179 = 3.35% | 0.75% | 4.5× | 0.003 |
   | default_12m | 8 / 162 = 4.94% | 1.73% | 2.8× | 0.009 |
   | fraud_12m | 11 / 179 = 6.15% | 6.07% | 1.0× | 0.88 |

4. **Dropping it costs little.** The lift rests on 6 churn and 8 default positives (8.2% and 5.1% of each task), and only 214 customers carry the flag at all.

The trade-off: if we keep it and it turns out to leak, every result built on it has to be retracted. If we drop it and it was honest, we lose a small signal affecting a handful of customers. We choose the safe side.

**How it could come back:** if the bank confirms *when* the flag is set and can supply its history with dates, it can return as a dated snapshot event. The pipeline would then cut it at the prediction date like any other event.

---

## 5. What to expect after the change

- **The churn probe score may go down.** That is the intended outcome: the previous number was partly inflated by the 2028 KYC status. The new number is the honest one. Default should move little, and fraud loses the "EXPIRED means safe" shortcut.
- **The model has to be retrained, not just re-probed.** Removing the columns changes the tokenizer vocabulary. Existing checkpoints are tied to the old tokenizer and will refuse to load with the new one, which is a deliberate safety check.
- **The profile goes from 13 attributes to 11, plus the 3 dated milestones.**

## 6. How to reproduce

```bash
.venv/Scripts/python experiments/06_profile_leak_checks.py   # all numbers in this document
```

Then rebuild the data with the new mapping (as in the repo [README](../README.md)):

```bash
.venv/Scripts/fluxtra-intake run data/raw --mapping configs/intake_mapping.yaml --out data/processed --now 2028-10-13
.venv/Scripts/pragmatiq tokenize data/processed --out outputs/pragmatiq/tok --config configs/pragmatiq_tokenizer.yaml --n-workers 4
```

*Note on numbers:* lifts here compare the flagged group with **everyone else**. [FEATURE_ENGINEERING.md](FEATURE_ENGINEERING.md) compared it with the **overall average**, so it shows slightly smaller lifts for the same data (EXPIRED churn: 11.5× there, 14.0× here). Both lead to the same conclusion.
