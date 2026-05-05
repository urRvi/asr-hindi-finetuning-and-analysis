# Josh Talks — Hindi Speech & Audio Research (Assignment)

This repo contains my solutions for the **Josh Talks AI Researcher Intern** assignment (Hindi ASR + transcript cleanup + spell checking + lattice-based evaluation).

## What’s inside

- **`q1_whisper_finetuning.py`**: Download/caching + preprocessing + fine-tune `openai/whisper-small` on Hindi data; evaluate on **FLEURS (hi_in)**; sample errors; apply a small code-switching post-fix.
- **`q2_asr_cleanup_pipeline.py`**: Text cleanup utilities:
  - number normalization (Hindi number-words → digits)
  - English token detection/tagging (`[EN]...[/EN]`, `[LOAN]...[/LOAN]`)
- **`q3_spell_checker.py`**: Hindi spell-checker with confidence scoring (Unicode validity + morphology + dictionary + optional char n-gram LM).
- **`q4_lattice_wer.py`**: Word-level lattice construction and **lattice-WER** demo to reduce “unfair” penalties for valid variants (digits vs words, script variants, synonyms, etc.).
- **`assignment_report.md`**: Write-up explaining approach, design choices, and examples.

## Data files in this repo

- **Present**
  - `q4_data.csv`: data used for Q4 (as provided/created during the assignment).
  - `unique_words.csv`: word list (CSV).
- **Not present (expected by scripts)**
  - `FT_Data.csv`: required by `q1_whisper_finetuning.py` (export of the “FT_Data” Google Sheet).
  - `unique_words.txt`: referenced by `q3_spell_checker.py` by default (one word per line).  
    If you only have `unique_words.csv`, you can convert it to a txt list, or change the script to point to the CSV.

## Requirements

- Python **3.10+** recommended
- For Q1 fine-tuning: a CUDA GPU is strongly recommended

Install dependencies (minimal set used by the scripts):

```bash
pip install torch torchaudio transformers datasets evaluate jiwer
pip install pandas numpy requests
pip install indic-nlp-library indicnlp
```

## How to run

### Q2 — cleanup pipeline (CPU-friendly)

```bash
python q2_asr_cleanup_pipeline.py
```

### Q3 — spell checker

```bash
python q3_spell_checker.py
```

Notes:
- If `unique_words.txt` is missing, the script runs a small demo list and still produces `spell_check_results.csv`.

### Q4 — lattice WER demo (self-contained)

```bash
python q4_lattice_wer.py
```

### Q1 — Whisper fine-tuning + FLEURS evaluation

```bash
python q1_whisper_finetuning.py
```

Notes:
- Requires `FT_Data.csv` in the repo root (same folder as the script).
- The script downloads audio/transcripts from the configured GCS bucket and caches them under `data/`.
- It evaluates both the pretrained baseline and the fine-tuned model on `google/fleurs` (`hi_in`, `test`).

## Outputs you should expect

- **Q1**: model checkpoints under `whisper-small-hindi/` and printed WER numbers.
- **Q2**: printed before/after examples for number normalization and English tagging.
- **Q3**: `spell_check_results.csv` with verdict/confidence/score.
- **Q4**: printed lattice bins + standard WER vs lattice WER comparison for demo examples.

## Report

See `assignment_report.md` for the full explanation and results summary.

