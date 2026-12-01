# Training the GRVT matrix: Kaggle or the VPS, measured

The operator asked for the recorded GRVT tape to be trained offline with Kaggle,
and for the VPS to be used instead if the transfer is blocked, slow or lagging.
Both paths were measured on 2026-12-01. The answer is that Kaggle works and the
VPS works, and they cost different things.

## What was measured

| measurement | value |
|---|---|
| the recording on the VPS | 109 symbols, 3.6 GB of raw JSONL, 2026-11-29 17:00 UTC to 2026-12-01 05:00 UTC |
| the recording packed one archive per symbol | 803 MB, so 4.5x smaller |
| the VPS's outbound bandwidth | 35 MB/s to a nearby CDN |
| the upload to Kaggle, measured on a 11.2 MB file | 3.0 MB/s averaged, 11 MB/s peak, 12 s wall including setup |
| the projected upload of the whole recording | about 20 minutes at the measured average |
| the VPS to this machine, over SFTP and over a shell | 0.03 MB/s, so about 39 hours for 3.6 GB |
| the trainer on the VPS, one symbol | 203 s and 480 MB peak RSS for `INTC_USDT_Perp`, 242 s and 333 MB for `HOOD_USDT_Perp` |
| the trainer on the VPS, four symbols at once | 561 s and 606 MB peak RSS, killed at the 600 MB limit |

The last two rows are the reason the choice is not simply "the VPS is closer to
the data". The box has 1967 MB of RAM and no swap, and the recorder service
holds a 600 MB ceiling of its own, so the trainer has to run one symbol at a
time.

## The decision

**Kaggle for the training.** The upload is about 20 minutes, which is not
"blocked, slow or lagging" by any reading, and Kaggle gives the training more
CPU and more memory than the box does. The VPS keeps doing what it is good at,
which is recording.

**The VPS keeps the recorder and will host the maker.** Pulling the recording
down to this machine is the option that does not work: 39 hours over the link
that was measured.

The two datasets are up:

- `opclown1/grvt-market-recording`, the recording, one tar.gz per symbol
- `opclown1/grvt-mm-code`, the trainer modules and the GRVT parameter registry

The credential is a bearer token of the `KGAT_...` form, which the Kaggle CLI
2.2.5 accepts through `KAGGLE_API_TOKEN`. It lives on the VPS in
`/root/.kaggle_token.env`, mode 600, and is never on a command line. The
username is `opclown1`.

## The environment notes, so the next run does not rediscover them

- `uv tool install kaggle` on the VPS pulls a Kaggle 1.x whose `six`
  dependency is missing from the resolved environment, and the CLI dies with
  `ModuleNotFoundError: No module named 'six'`. The fix is
  `uv pip install --python /root/.local/share/uv/tools/kaggle/bin/python six`
  after pinning `kaggle==2.2.5`.
- Kaggle 2.x names the metadata file `dataset-metadata.json`, not
  `datasets-metadata.json`, and a dataset needs it at the root of the folder.
- `kaggle datasets create` in 2.x takes the title from the metadata file, so
  there is no title flag; `-r zip` zips a sub-directory into one archive and
  `-r skip` uploads the files as they are.
- The trainer needs the parameter registry at `params/params_grvt.json`
  relative to its own directory, because it reads the recording-directory to
  symbol mapping from it.

## What the matrix the training produces is worth

The same trainer, run over the 30 locally recorded symbols on this machine,
produced 540 cells, 85 trained and **3 usable**. The detail is in
`docs/grvt-model-matrix-design.md`. The short version is that the models have
signal, a median out-of-sample AUC of 0.632 against a 0.45 precision bar, and
that the recording is too short for the toxicity cells to train at all.

Two of the three paths the training has to take are settled by measurement: the
data goes to Kaggle, and the matrix comes back the same way.
