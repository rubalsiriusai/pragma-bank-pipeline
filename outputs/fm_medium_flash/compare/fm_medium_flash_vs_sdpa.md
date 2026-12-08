# fm_medium: flash-attn (ours) vs SDPA (Yogesh), same script, split, schedule, GPU

Compared over steps 1-750 (both runs reached them).

| metric | Yogesh (SDPA) | ours (flash-attn) | change |
|---|---:|---:|---:|
| training throughput, median tokens/s (steps 30-750) | 38,636 | 45,368 | **1.17x** |
| seconds per optimiser step (262,656 tokens) | 6.80 | 5.79 | |
| training time to step 750 (excl. evals) | 85 min | 78 min | 1.09x faster |
| peak GPU memory (GB) | 12.02 | 8.88 | -3.14 GB |
| CPU utilisation, 4 cores (mean %) | not recorded | 26.3 | |
| busiest CPU core (mean %) | not recorded | 72.3 | |
| GPU utilisation (mean %) | not recorded | 83.5 | |
| host RAM peak (GB) | not recorded | 10.5 | |

## Held-out evaluation (150 fixed customers per part)

| step | val loss Y / ours | test loss Y / ours | val acc Y / ours | val ppl Y / ours |
|---:|---|---|---|---|
| 250 | 2.0931 / 1.8641 | 2.0718 / 1.8736 | 0.7190 / 0.7471 | 2.789 / 2.404 |
| 500 | 1.8308 / 1.7181 | 1.8094 / 1.7312 | 0.7940 / 0.7941 | 2.077 / 2.056 |
| 750 | 1.7685 / 1.6505 | 1.7469 / 1.6651 | 0.8145 / 0.8206 | 1.945 / 1.908 |
