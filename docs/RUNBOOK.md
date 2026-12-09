# Runbook

Steps 1-6: acceptance gate A (done 2026-12-02, PASS). Step 7: E0 and E1.

Long commands run in the background with `nohup ... &` (no tmux). Every new login shell needs
`export ENVELOPE_ROOT=/scratch/zt1/project/msml610/user/$USER/envelope` first.

Everything up to the gate. E0 begins only after the gate prints `GATE A: PASS` (preregistration D8, D9).

## 1. On the Mac: AAE (by hand, ~2 min)

GEDE's 402 Argument Annotated Essays human texts must come from TU Darmstadt; their server blocks scripted
downloads. Open <https://tudatalib.ulb.tu-darmstadt.de/items/9177c48c-8bd5-4881-9cb4-0632b5941464>, read the
licence, download the archive, and put it at `upstream/aae_raw/ArgumentAnnotatedEssays-2.0.zip`.

## 2. On the Mac: export GEDE and draw the gate sample (seconds)

```bash
cd ~/idealens-envelope
python3 -I -c "import sys; sys.path.insert(0,'src'); from envelope.gede import main; sys.argv=['gede','upstream/gede_raw/database.db','data/gede/gede.jsonl','--aae','upstream/aae_raw/ArgumentAnnotatedEssays-2.0.zip']; main()"
python3 -I -c "import sys; sys.path.insert(0,'src'); from envelope.gate import main; sys.argv=['gate','sample','data/gede/gede.jsonl','data/gate/gate_sample.jsonl']; main()"
python3 -I -c "import sys; sys.path.insert(0,'src'); from envelope.gate import main; sys.argv=['gate','smoke','data/gate/gate_sample.jsonl','data/gate/smoke.jsonl']; main()"
```

Check: the export prints `human 916` against the paper's 915, and the sample prints 3,316 documents (916 + 900 + 600 + 900).
Done on 2026-11-30; hashes in the preregistration, D12.

## 3. Copy to Zaratan

```bash
rsync -av --exclude upstream --exclude .venv ~/idealens-envelope/ <user>@login.zaratan.umd.edu:~/idealens-envelope/
```

## 4. On Zaratan, on login-3: venv (~20 min) and weights (~15 min)

Where things live (measured 2026-12-01): the group quota has ~62 GB free, enough for the venv (~9 GB) and Qwen
(30.9 GB). The ~63 GB IdeaLens goes to login-3's local /tmp (5.6 TB free, outside every quota); `score_staged.sh` copies
it to the GPU node's local /tmp with `sbcast` per job. Login nodes each have their own /tmp, so always work on login-3.

```bash
ssh login-3            # if you landed on another login node
# (originally run inside tmux; now use nohup ... & as in step 7)
cd ~/idealens-envelope
export ENVELOPE_ROOT=/scratch/zt1/project/msml610/user/$USER/envelope
bash slurm/setup.sh 2>&1 | tee setup.log
bash slurm/download.sh qwen idealens 2>&1 | tee download.log
```

## 5. Smoke test (8 documents)

```bash
sbatch -A msml610-class --time=02:00:00 slurm/extract.sbatch data/gate/smoke.jsonl runs/smoke/open 1
# when it finishes, on login-3:
salloc -A msml610-class -p gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G -t 01:00:00 \
  bash slurm/score_staged.sh runs/smoke/open/outlines_r0.jsonl runs/smoke/open/scores_r0.jsonl IdeaLens
```

Paste `logs/extract-*.out` and the salloc output. Healthy: 8 formats; 8 outlines with 0 failed; the sbcast verify line
matches; 8 scores, each with a `p_human`. "Stuck" means the `waiting for vLLM` line is unchanged for 15 minutes.

## 6. The gate (3,316 documents, ~6-10 GPU-hours of extraction)

```bash
sbatch -A msml610-class slurm/extract.sbatch data/gate/gate_sample.jsonl runs/gate/open 1
# after it finishes, on login-3 (wrap in nohup ... & to survive a closed terminal):
salloc -A msml610-class -p gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G -t 04:00:00 \
  bash slurm/score_staged.sh runs/gate/open/outlines_r0.jsonl runs/gate/open/scores_r0.jsonl IdeaLens
source $ENVELOPE_ROOT/venv/bin/activate
python -m envelope.gate evaluate data/gate/gate_sample.jsonl runs/gate/open/scores_r0.jsonl --json runs/gate/gate_A.json
```

The extract job resumes if it hits the 12 h limit: submit the same command again.

## 7. E0 and E1 (prereg. D13-D17)

### 7a. Mac: the E1 draw and the deterministic arms (done 2026-12-02; hashes in D17), then copy

```bash
cd ~/idealens-envelope
python3 -I -c "import sys; sys.path.insert(0,'src'); from envelope.e1 import main; sys.argv=['e1','sample','upstream/gede_raw/database.db','data/gede/gede.jsonl','data/e1']; main()"
python3 -I -c "import sys; sys.path.insert(0,'src'); from envelope.e1 import main; sys.argv=['e1','perturb','data/e1']; main()"
rsync -av --exclude upstream --exclude .venv --exclude runs ~/idealens-envelope/ <user>@login.zaratan.umd.edu:~/idealens-envelope/
```

### 7b. login-3: weights, E0 draw, four extraction jobs

```bash
cd ~/idealens-envelope && export ENVELOPE_ROOT=/scratch/zt1/project/msml610/user/$USER/envelope
source slurm/common.sh && activate
nohup bash slurm/download.sh proselens embed < /dev/null > download2.log 2>&1 &
python -m envelope.e0 select runs/gate/open data/gate/gate_sample.jsonl data/e0 runs/e0/open
sbatch -A msml610-class slurm/extract.sbatch data/e0/e0_sample.jsonl runs/e0/open 3 1
sbatch -A msml610-class slurm/extract.sbatch data/e1/clean.jsonl runs/e1/clean 2
sbatch -A msml610-class slurm/extract.sbatch data/e1/dipper.jsonl runs/e1/B 1
PREP='python -u -m envelope.e1 synonym data/e1 --base-url $BASE_URL --served-name qwen' \
  sbatch -A msml610-class slurm/extract.sbatch data/e1/S.jsonl runs/e1/S 1     # synonym arm v2 (D19)
sbatch -A msml610-class slurm/extract.sbatch data/e1/C.jsonl runs/e1/C 1
```

E0 is ~414 extractions (~2-3 h); E1 clean and C are ~800 each (~4-5 h), B and S ~400 each (~2-3 h).
(As actually run on 2026-12-02, job B was given data/e1/B.jsonl from the failed v1 synonym step; see D19.) A job that hits its limit resumes when resubmitted with
the same command. When download2.log says `download done`, check ProseLens:
`python slurm/verify_weights.py rishanthrajendhran/ProseLens b1f0a1cb9b3fd08022f6b78cc40f4d59af591df9 /tmp/$USER/envelope-models/ProseLens --exclude adapter/`

### 7c. login-3, after all four jobs: collect, score, preservation, analysis

```bash
python -m envelope.collect data runs
nohup bash -c "salloc -A msml610-class -p gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G -t 04:00:00 bash slurm/score_staged.sh runs/score/idealens_in.jsonl runs/score/idealens_out.jsonl IdeaLens; salloc -A msml610-class -p gpu --gres=gpu:h100:1 --cpus-per-task=8 --mem=96G -t 04:00:00 bash slurm/score_staged.sh runs/score/proselens_in.jsonl runs/score/proselens_out.jsonl ProseLens" < /dev/null > score_e0e1.log 2>&1 &
sbatch -A msml610-class slurm/preserve.sbatch
# needs all five extraction jobs (E0, clean, B, C, S); when score_e0e1.log shows both "records scored" lines and logs/preserve-*.out shows "wrote":
python -m envelope.e0 analyze data/e0 runs
python -m envelope.e1 analyze data/e1 runs
```

## 8. E2 (prereg. D20)

Mac: `python3 -I -c "import sys; sys.path.insert(0,'src'); from envelope.e2 import main; sys.argv=['e2','build','upstream/twicetold_raw','configs/twicetold_genre_strata.json','data/e2']; main()"`
(done 2026-12-02), then rsync as in 7a. login-3:

```bash
sbatch -A msml610-class slurm/extract.sbatch data/e2/twicetold.jsonl runs/e2/open 4
```

~400 extractions (~1 h). `envelope.collect` picks E2 up with E0 and E1; afterwards `python -m envelope.e2 analyze data/e2 runs`.

## 9. E3 (prereg. D21)

Mac: `python3 -I -c "import sys; sys.path.insert(0,'src'); from envelope.e3 import main; sys.argv=['e3','meta','upstream/gede_raw/database.db','data/gede/gede.jsonl','upstream/aae_raw/ArgumentAnnotatedEssays-2.0','data/e3']; main()"`
(done 2026-12-02), then rsync as in 7a. login-3:

```bash
python -m envelope.e3 select data/e3 runs/gate/open
PREP='python -u -m envelope.e3 generate data/e3 --base-url $BASE_URL --served-name qwen' \
  sbatch -A msml610-class slurm/extract.sbatch data/e3/E3.jsonl runs/e3/open 1
```

900 generations (~15 min) then ~900 extractions (~2-3 h). After E1's and E3's extraction jobs: `sbatch -A msml610-class
slurm/preserve.sbatch e1 e3`; after scoring, `python -m envelope.e3 analyze data/e3 runs`.
