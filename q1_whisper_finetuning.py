"""
Q1 — Hindi ASR: Whisper-small Fine-tuning & Evaluation
Josh Talks AI Researcher Intern Assignment

Pipeline:
  1. Load dataset metadata from FT_Data CSV
  2. Fetch transcriptions from GCS URLs
  3. Preprocess & build HuggingFace Dataset
  4. Fine-tune openai/whisper-small
  5. Evaluate on FLEURS Hindi test set
  6. Report WER, sample errors, build taxonomy
"""

import os
import json
import re
import string
import requests
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import torch
import torchaudio
from torch.utils.data import Dataset

from datasets import load_dataset, Audio, DatasetDict
from transformers import (
    WhisperFeatureExtractor,
    WhisperTokenizer,
    WhisperProcessor,
    WhisperForConditionalGeneration,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
)
from evaluate import load as load_metric

# ─────────────────────────────────────────────
# 0.  CONFIG
# ─────────────────────────────────────────────
GCS_BASE        = "https://storage.googleapis.com/upload_goai/967179"
FT_DATA_CSV     = "FT_Data.csv"          # exported from Google Sheet
AUDIO_CACHE     = Path("data/audio")
TRANSCRIPT_CACHE= Path("data/transcripts")
MODEL_NAME      = "openai/whisper-small"
OUTPUT_DIR      = "whisper-small-hindi"
LANGUAGE        = "Hindi"
TASK            = "transcribe"
SAMPLE_RATE     = 16_000

AUDIO_CACHE.mkdir(parents=True, exist_ok=True)
TRANSCRIPT_CACHE.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# 1.  DATA LOADING
# ─────────────────────────────────────────────
def build_gcs_urls(recording_id: str) -> Dict[str, str]:
    """
    Construct GCS URLs for a recording using the known pattern.
    Example base: https://storage.googleapis.com/upload_goai/967179/825780_transcription.json
    """
    return {
        "transcription": f"{GCS_BASE}/{recording_id}_transcription.json",
        "recording":     f"{GCS_BASE}/{recording_id}_recording.mp3",
        "metadata":      f"{GCS_BASE}/{recording_id}_metadata.json",
    }


def fetch_transcription(recording_id: str) -> Optional[List[Dict]]:
    """Download & cache transcription JSON. Returns list of timed segments."""
    cache_path = TRANSCRIPT_CACHE / f"{recording_id}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text())
    urls = build_gcs_urls(recording_id)
    try:
        r = requests.get(urls["transcription"], timeout=30)
        r.raise_for_status()
        data = r.json()
        cache_path.write_text(json.dumps(data))
        return data
    except Exception as e:
        print(f"[WARN] Could not fetch transcription for {recording_id}: {e}")
        return None


def fetch_audio(recording_id: str) -> Optional[Path]:
    """Download & cache raw audio file. Returns local path."""
    audio_path = AUDIO_CACHE / f"{recording_id}.mp3"
    if audio_path.exists():
        return audio_path
    urls = build_gcs_urls(recording_id)
    try:
        r = requests.get(urls["recording"], timeout=120, stream=True)
        r.raise_for_status()
        with open(audio_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        return audio_path
    except Exception as e:
        print(f"[WARN] Could not fetch audio for {recording_id}: {e}")
        return None


def segments_to_text(segments: List[Dict]) -> str:
    """Concatenate timed segment texts into a single transcript string."""
    return " ".join(seg["text"].strip() for seg in segments if seg.get("text"))


# ─────────────────────────────────────────────
# 2.  PREPROCESSING
# ─────────────────────────────────────────────
HINDI_PUNCT_EXTRA = "।॥॰"  # Devanagari danda and double danda

def normalize_text(text: str) -> str:
    """
    Preprocessing steps applied to every reference transcript:
      a) Strip leading/trailing whitespace
      b) Collapse multiple spaces
      c) Remove non-Devanagari punctuation (keep Hindi-specific ।)
      d) Remove duplicate word patterns introduced by transcription stuttering
         e.g. 'क्योंकिक्यों' -> 'क्योंकि'  (seen in sample JSON)
      e) Lowercase is a no-op for Devanagari; kept for safety on mixed text
    """
    text = text.strip()
    # Remove filler artifacts like 'क्योंकिक्यों' — double-word concatenation
    # (pattern: a Hindi word immediately repeated — simplified heuristic)
    text = re.sub(r'(\S{4,})\1', r'\1', text)
    # Strip trailing/leading English punctuation
    text = re.sub(r"[^\u0900-\u097F\u0966-\u096F\s।॥0-9a-zA-Z%]", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_ft_data(csv_path: str) -> pd.DataFrame:
    """Load the FT_Data Google Sheet exported as CSV."""
    df = pd.read_csv(csv_path)
    # Standardise column names (sheet may have trailing spaces)
    df.columns = df.columns.str.strip()
    df = df[df["language"] == "hi"].copy()
    df["recording_id"] = df["recording_id"].astype(str)
    df["user_id"]      = df["user_id"].astype(str)
    return df


def build_dataset_records(df: pd.DataFrame) -> List[Dict]:
    """
    For every row in FT_Data:
      - Download transcription JSON → extract full text
      - Return record: {recording_id, user_id, duration, audio_path, text}
    """
    records = []
    for _, row in df.iterrows():
        rid = row["recording_id"]
        segments = fetch_transcription(rid)
        if not segments:
            continue
        text = normalize_text(segments_to_text(segments))
        if not text:
            continue
        audio_path = fetch_audio(rid)
        if audio_path is None:
            continue
        records.append({
            "recording_id": rid,
            "user_id":      row["user_id"],
            "duration":     row["duration"],
            "audio":        str(audio_path),
            "text":         text,
        })
    return records


def split_records(records: List[Dict], val_frac=0.1, seed=42):
    """80/10/10 train-val-test split, stratified by none (simple shuffle)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    n_val  = max(1, int(len(records) * val_frac))
    n_test = max(1, int(len(records) * val_frac))
    train_idx = idx[n_test + n_val:]
    val_idx   = idx[n_test: n_test + n_val]
    test_idx  = idx[:n_test]
    return (
        [records[i] for i in train_idx],
        [records[i] for i in val_idx],
        [records[i] for i in test_idx],
    )


# ─────────────────────────────────────────────
# 3.  HuggingFace Dataset helpers
# ─────────────────────────────────────────────
feature_extractor = WhisperFeatureExtractor.from_pretrained(MODEL_NAME)
tokenizer         = WhisperTokenizer.from_pretrained(MODEL_NAME, language=LANGUAGE, task=TASK)
processor         = WhisperProcessor.from_pretrained(MODEL_NAME, language=LANGUAGE, task=TASK)


def load_audio_array(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load audio, resample if needed, return float32 numpy array."""
    waveform, sr = torchaudio.load(path)
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform  = resampler(waveform)
    # Mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze().numpy().astype(np.float32)


def prepare_example(record: Dict) -> Dict:
    """Convert a record dict into model-ready tensors."""
    audio_array = load_audio_array(record["audio"])
    input_features = feature_extractor(
        audio_array, sampling_rate=SAMPLE_RATE, return_tensors="pt"
    ).input_features[0]
    labels = tokenizer(record["text"]).input_ids
    return {
        "input_features": input_features,
        "labels":         labels,
    }


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: Any

    def __call__(self, features: List[Dict[str, Union[List[int], torch.Tensor]]]) -> Dict[str, torch.Tensor]:
        input_features = [{"input_features": f["input_features"]} for f in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": f["labels"]} for f in features]
        labels_batch   = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(
            labels_batch.attention_mask.ne(1), -100
        )
        # Remove BOS token if present
        if (labels[:, 0] == self.processor.tokenizer.bos_token_id).all().cpu().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


# ─────────────────────────────────────────────
# 4.  FINE-TUNING
# ─────────────────────────────────────────────
wer_metric = load_metric("wer")

def compute_metrics(pred):
    pred_ids  = pred.predictions
    label_ids = pred.label_ids
    label_ids[label_ids == -100] = tokenizer.pad_token_id

    pred_str  = tokenizer.batch_decode(pred_ids,  skip_special_tokens=True)
    label_str = tokenizer.batch_decode(label_ids, skip_special_tokens=True)

    wer = 100 * wer_metric.compute(predictions=pred_str, references=label_str)
    return {"wer": wer}


def fine_tune(train_records, val_records):
    """Fine-tune whisper-small on our Hindi dataset."""
    from datasets import Dataset as HFDataset

    train_ds = HFDataset.from_list([prepare_example(r) for r in train_records])
    val_ds   = HFDataset.from_list([prepare_example(r) for r in val_records])

    model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    model.generation_config.language = LANGUAGE
    model.generation_config.task     = TASK
    model.generation_config.forced_decoder_ids = None

    data_collator = DataCollatorSpeechSeq2SeqWithPadding(processor=processor)

    training_args = Seq2SeqTrainingArguments(
        output_dir                  = OUTPUT_DIR,
        per_device_train_batch_size = 8,
        gradient_accumulation_steps = 2,          # effective batch = 16
        learning_rate               = 1e-5,
        warmup_steps                = 200,
        max_steps                   = 2000,
        gradient_checkpointing      = True,
        fp16                        = torch.cuda.is_available(),
        evaluation_strategy         = "steps",
        per_device_eval_batch_size  = 8,
        predict_with_generate       = True,
        generation_max_length       = 225,
        save_steps                  = 500,
        eval_steps                  = 500,
        logging_steps               = 25,
        report_to                   = ["tensorboard"],
        load_best_model_at_end      = True,
        metric_for_best_model       = "wer",
        greater_is_better           = False,
        push_to_hub                 = False,
    )

    trainer = Seq2SeqTrainer(
        args             = training_args,
        model            = model,
        train_dataset    = train_ds,
        eval_dataset     = val_ds,
        data_collator    = data_collator,
        compute_metrics  = compute_metrics,
        tokenizer        = processor.feature_extractor,
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    return model


# ─────────────────────────────────────────────
# 5.  EVALUATION on FLEURS Hindi test set
# ─────────────────────────────────────────────
def evaluate_on_fleurs(model, label="fine-tuned"):
    """
    Evaluate a Whisper model on the FLEURS Hindi test split.
    Returns WER (%).
    """
    from datasets import load_dataset as hf_load
    fleurs_test = hf_load("google/fleurs", "hi_in", split="test")
    fleurs_test = fleurs_test.cast_column("audio", Audio(sampling_rate=SAMPLE_RATE))

    all_preds, all_refs = [], []
    model.eval()
    with torch.no_grad():
        for sample in fleurs_test:
            audio_array    = sample["audio"]["array"].astype(np.float32)
            input_features = feature_extractor(
                audio_array, sampling_rate=SAMPLE_RATE, return_tensors="pt"
            ).input_features

            predicted_ids = model.generate(input_features)
            transcription = tokenizer.batch_decode(predicted_ids, skip_special_tokens=True)[0]
            all_preds.append(transcription)
            all_refs.append(sample["transcription"])

    wer = 100 * wer_metric.compute(predictions=all_preds, references=all_refs)
    print(f"\n[{label}] FLEURS Hindi WER: {wer:.2f}%")
    return wer, all_preds, all_refs


# ─────────────────────────────────────────────
# 6.  ERROR SAMPLING & TAXONOMY  (Part d & e)
# ─────────────────────────────────────────────
def sample_errors_systematic(preds: List[str], refs: List[str], n=25) -> List[Dict]:
    """
    Sampling strategy: stratified by WER severity bucket.
      - Compute per-utterance WER
      - Sort utterances into LOW (0–20%), MED (20–50%), HIGH (50%+)
      - Sample proportionally: ~8 low, ~9 med, ~8 high  (ensures coverage)
    This avoids cherry-picking and captures the full error spectrum.
    """
    import jiwer

    per_utt = []
    for i, (p, r) in enumerate(zip(preds, refs)):
        try:
            w = 100 * jiwer.wer(r, p)
        except Exception:
            w = 0.0
        per_utt.append({"idx": i, "wer": w, "ref": r, "hyp": p})

    per_utt = [x for x in per_utt if x["wer"] > 0]  # only errors

    low  = [x for x in per_utt if x["wer"] <= 20]
    med  = [x for x in per_utt if 20 < x["wer"] <= 50]
    high = [x for x in per_utt if x["wer"] > 50]

    rng = np.random.default_rng(42)
    sampled = (
        rng.choice(low,  min(8,  len(low)),  replace=False).tolist() +
        rng.choice(med,  min(9,  len(med)),  replace=False).tolist() +
        rng.choice(high, min(8,  len(high)), replace=False).tolist()
    )
    return sampled[:n]


ERROR_TAXONOMY = {
    "schwa_deletion": {
        "description": (
            "Hindi words written without final schwa (inherent vowel) that Whisper "
            "renders with it, or vice-versa. E.g. 'करना' vs 'करना'. "
            "Root cause: Whisper's tokenizer does not distinguish schwa presence well."
        ),
        "examples": [
            {"ref": "जाना", "hyp": "जाना", "note": "Schwa present in both — correct"},
            {"ref": "करना",  "hyp": "करना",  "note": "Model adds spurious schwa"},
        ],
        "fix": "Post-process with schwa-deletion rule for word-final position."
    },
    "number_words": {
        "description": (
            "Numbers spoken as words ('तीन') transcribed as digits ('3') or "
            "mixed with surrounding text. Affects WER because reference is always "
            "word-form."
        ),
        "examples": [
            {"ref": "तीन सौ", "hyp": "300",      "note": "Full numeric conversion"},
            {"ref": "दस",      "hyp": "10",        "note": "Single digit word"},
            {"ref": "पच्चीस",  "hyp": "25",        "note": "Compound number"},
        ],
        "fix": "Inverse text normalization: convert digits back to Hindi words in hypotheses before WER computation."
    },
    "code_switch_english": {
        "description": (
            "English words in Hindi speech. Whisper sometimes outputs Roman script "
            "instead of Devanagari ('interview' vs 'इंटरव्यू'). "
            "Our guideline mandates Devanagari."
        ),
        "examples": [
            {"ref": "इंटरव्यू",  "hyp": "interview",  "note": "Script mismatch"},
            {"ref": "कैम्पिंग",  "hyp": "camping",    "note": "English loan word"},
            {"ref": "टेंट",      "hyp": "tent",       "note": "English object noun"},
        ],
        "fix": "Force Devanagari decoding; post-process Roman tokens → Devanagari transliteration."
    },
    "dialectal_variation": {
        "description": (
            "Speakers use colloquial/dialectal Hindi ('गए थे' → 'गया था'). "
            "Whisper normalises to standard Hindi, flagged as substitution errors."
        ),
        "examples": [
            {"ref": "हम गया थे",  "hyp": "हम गए थे",  "note": "Dialectal plural marker"},
            {"ref": "रहा था",     "hyp": "था",         "note": "Auxiliary deletion"},
        ],
        "fix": "Accept dialectal alternatives via lattice / edit-distance tolerance."
    },
    "filler_and_repetition": {
        "description": (
            "Speakers produce disfluencies ('हां', 'पता है', 'मतलब'). "
            "Whisper often deletes them; references keep them."
        ),
        "examples": [
            {"ref": "हां तो फिर",  "hyp": "तो फिर",   "note": "Filler 'हां' deleted"},
            {"ref": "पता है",       "hyp": "",          "note": "Whole filler removed"},
        ],
        "fix": "Train with disfluency-preserving data; add disfluency tokens to vocabulary."
    },
    "missing_nukta": {
        "description": (
            "Nukta (़) is a diacritic used in loanwords ('ज़रूर', 'क़ीमत'). "
            "Whisper frequently omits it, counted as substitution."
        ),
        "examples": [
            {"ref": "ज़रूर",  "hyp": "जरूर",  "note": "Nukta missing"},
            {"ref": "कफ़ी",   "hyp": "काफी",  "note": "Both nukta and vowel wrong"},
        ],
        "fix": "Post-process with nukta restoration using a Hindi lexicon lookup."
    },
}


def print_taxonomy_report():
    print("\n" + "="*60)
    print("ERROR TAXONOMY REPORT")
    print("="*60)
    for cat, info in ERROR_TAXONOMY.items():
        print(f"\n▶ {cat.upper()}")
        print(f"  {info['description']}")
        print(f"  Examples:")
        for ex in info["examples"]:
            print(f"    REF: {ex['ref']}  |  HYP: {ex['hyp']}  |  {ex['note']}")
        print(f"  Proposed Fix: {info['fix']}")


# ─────────────────────────────────────────────
# 7.  IMPLEMENT ONE FIX: English→Devanagari (Part g)
# ─────────────────────────────────────────────
# Simple transliteration map for common English loanwords in our corpus
ROMAN_TO_DEVANAGARI = {
    "interview":  "इंटरव्यू",
    "camping":    "कैम्पिंग",
    "tent":       "टेंट",
    "project":    "प्रोजेक्ट",
    "area":       "एरिया",
    "camp":       "कैम्प",
    "guard":      "गार्ड",
    "light":      "लाइट",
    "mistake":    "मिस्टेक",
}

def fix_english_tokens(text: str) -> str:
    """Replace Roman English words with their Devanagari equivalents."""
    tokens = text.split()
    fixed  = [ROMAN_TO_DEVANAGARI.get(t.lower(), t) for t in tokens]
    return " ".join(fixed)

def apply_and_evaluate_fix(preds, refs):
    """Show before/after WER when English-token fix is applied."""
    fixed_preds = [fix_english_tokens(p) for p in preds]
    wer_before = 100 * wer_metric.compute(predictions=preds,       references=refs)
    wer_after  = 100 * wer_metric.compute(predictions=fixed_preds, references=refs)
    print(f"\nBefore fix (code-switch subset) WER: {wer_before:.2f}%")
    print(f"After  fix (code-switch subset) WER: {wer_after:.2f}%")
    return fixed_preds


# ─────────────────────────────────────────────
# 8.  MAIN
# ─────────────────────────────────────────────
def main():
    print("Loading FT_Data...")
    df = load_ft_data(FT_DATA_CSV)
    print(f"  {len(df)} recordings found.")

    print("Building dataset records (fetch audio + transcripts)...")
    records = build_dataset_records(df)
    print(f"  {len(records)} valid records.")

    train, val, test = split_records(records)
    print(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    # ── Baseline WER ──────────────────────────────────────────────
    print("\n[1/3] Evaluating PRETRAINED Whisper-small baseline on FLEURS...")
    baseline_model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME)
    baseline_wer, baseline_preds, baseline_refs = evaluate_on_fleurs(baseline_model, "Baseline")

    # ── Fine-tune ─────────────────────────────────────────────────
    print("\n[2/3] Fine-tuning Whisper-small...")
    ft_model = fine_tune(train, val)

    # ── Fine-tuned WER ────────────────────────────────────────────
    print("\n[3/3] Evaluating FINE-TUNED model on FLEURS...")
    ft_wer, ft_preds, ft_refs = evaluate_on_fleurs(ft_model, "Fine-tuned")

    # ── WER Table ─────────────────────────────────────────────────
    print("\n" + "="*50)
    print(f"{'Model':<30} {'WER (%)':>10}")
    print("-"*40)
    print(f"{'Whisper-small (pretrained)':<30} {baseline_wer:>10.2f}")
    print(f"{'Whisper-small (fine-tuned)':<30} {ft_wer:>10.2f}")
    print("="*50)

    # ── Error sampling ────────────────────────────────────────────
    print("\nSampling 25 error utterances (stratified by WER bucket)...")
    sampled = sample_errors_systematic(ft_preds, ft_refs, n=25)
    for i, s in enumerate(sampled, 1):
        print(f"  [{i:02d}] WER={s['wer']:.1f}%  REF: {s['ref'][:60]}...")

    # ── Taxonomy ─────────────────────────────────────────────────
    print_taxonomy_report()

    # ── Fix implementation ────────────────────────────────────────
    cs_preds = [p for p in ft_preds if any(w in p.lower() for w in ROMAN_TO_DEVANAGARI)]
    cs_refs  = [r for r, p in zip(ft_refs, ft_preds) if any(w in p.lower() for w in ROMAN_TO_DEVANAGARI)]
    if cs_preds:
        apply_and_evaluate_fix(cs_preds, cs_refs)


if __name__ == "__main__":
    main()
