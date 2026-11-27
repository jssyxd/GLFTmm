# Rolling (walk-forward) training summary

train 20.0 min / test 5.0 min / purge 1.00 min, threshold picked on the train tail, metrics on the test fold.

| symbol | rows | coverage h | folds | up auc | up P | up cut | up pass | up usable | dn auc | dn P | dn cut | dn pass | dn usable |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| rh:INTC | 65307 | 1.513 | 6 | 0.599 | 0.415 | 0.309 | 0.33 | False | 0.561 | 0.198 | 0.703 | 0.0 | False |
| rh:NVDA | 84427 | 1.513 | 6 | 0.533 | 0.47 | 0.266 | 0.0 | False | 0.487 | 0.337 | 0.978 | 0.0 | False |
| rh:QQQ | 90181 | 1.513 | 6 | 0.544 | 0.287 | 0.782 | 0.0 | False | 0.557 | 0.223 | 0.829 | 0.0 | False |
| rh:SPY | 83111 | 1.513 | 6 | 0.617 | 0.145 | 0.673 | 0.0 | False | 0.564 | 0.108 | 0.474 | 0.0 | False |
| rh:USO | 16731 | 1.513 | 6 | 0.469 | 0.063 | 0.634 | 0.0 | False | 0.604 | 0.13 | 0.099 | 0.0 | False |
| rh:XAG | 89544 | 1.513 | 6 | 0.567 | 0.224 | 0.764 | 0.0 | False | 0.57 | 0.435 | 0.232 | 0.33 | False |
