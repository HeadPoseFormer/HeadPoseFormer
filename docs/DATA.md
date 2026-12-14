# Data

## Source and license

The corpus is derived from the **Berkeley Open Extended Reality Recordings 2023 (BOXRR-23)** dataset
(Nair et al., IEEE TVCG 2024, doi:10.25350/B5NP4V; <https://rdi.berkeley.edu/metaverse/boxrr-23/>), provided by
the 9th ABC Challenge. BOXRR-23 is licensed under CC BY-NC-SA 4.0 and an ethical data use agreement that
forbids, among other things, attempts to identify the recorded users. **Accept both before building the corpus.**
This repository does not redistribute the data or the preprocessed corpus.

## Building the corpus

```bash
pip install -r requirements.txt
python data_pipeline/build_corpus_full.py --workers 8
```

* **Source.** The script reads the BOXRR-23 copy on Hugging Face (`cschell/boxrr-23`), pinned by default to
  snapshot `af25be3ef76b176fbee0a094e82d97a611f9c950`, the one used for the paper (`--revision latest` reads the
  newest snapshot instead). It processes every user archive in parallel and can resume after an interruption.
* **Disk.** The source archives total several terabytes. Each archive is downloaded, processed and deleted in
  turn, so far less is needed at once; `--min-free-gb` and `--disk-factor` control the reserve.
* **Output.** One HDF5 file per user in `data/processed/corpus/users/`, plus logs and an acquisition audit in
  `reports/corpus/full_dataset/`.

## Preprocessing (`data_pipeline/preprocess_expanded_v2.py`)

Applied to the head-mounted display stream of every recording, following the challenge rules:

1. discard the first 5 s of each session;
2. keep sessions whose median sampling rate is 85–110 Hz;
3. keep sessions with sustained motion: median sweep above 17° and median angular velocity above 15°/s,
   computed per 5 s window on Euler angles;
4. remove invalid and non-finite samples and duplicated timestamps, and normalise quaternions;
5. split segments at gaps longer than 100 ms instead of interpolating across them;
6. resample each segment to a uniform 100 Hz grid with SLERP and hemisphere-align consecutive quaternions
   (q_t ← −q_t when ⟨q_t, q_{t−1}⟩ < 0).

The script's SHA-256 is `78b4c3a930e2147ff8667945c1e9e709ca95fc82e113b3e0c425a13dc8e3686b`; the corpus
builder records it, and refuses to mix outputs of different versions.

## The paper's corpus

| item | value |
|---|---|
| user archives processed | 105,632 of 105,852 (220 failed with recording errors) |
| users with retained motion | 13,364 |
| segments | 112,109 |
| samples (100 Hz) | 1,654,118,646 (4,594.77 h) |
| quaternion order | w, x, y, z |

## Splits and windows

The trainers assign each user to train (80 %), validation (10 %) or test (10 %) from a SHA-256 hash of the user
ID: 10,677, 1,357 and 1,330 users with retained motion. No user appears in two splits. Training draws at most 300
random chunks per user; validation and test use up to 40 non-overlapping 420-sample windows per user (46,474
test windows in the paper).

## Pipeline files

| file | role |
|---|---|
| `build_corpus_full.py` | plans and runs the acquisition over every user archive, in parallel and resumable, pinned to the paper's snapshot |
| `build_corpus_managed.py` | per-archive download, decoding, verification and HDF5 writing; the full runner uses it as its worker |
| `preprocess_expanded_v2.py` | the preprocessing and challenge filters above, imported by the worker (its own command-line entry point was used for early pilot checks and is not needed) |
