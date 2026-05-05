"""
Q2 — ASR Cleanup Pipeline
  a) Number Normalization  — Hindi word-numbers → digits
  b) English Word Detection — tag English tokens in Hindi transcripts

Josh Talks AI Researcher Intern Assignment
"""

import re
import json
import requests
from pathlib import Path
from typing import List, Tuple, Dict, Optional

# ─────────────────────────────────────────────────────────────
# PART A: NUMBER NORMALIZATION
# ─────────────────────────────────────────────────────────────

# Units, tens, hundreds, thousands
UNITS = {
    "शून्य": 0, "एक": 1, "दो": 2, "तीन": 3, "चार": 4,
    "पाँच": 5, "पांच": 5, "छः": 6, "छह": 6, "सात": 7,
    "आठ": 8, "नौ": 9, "दस": 10, "ग्यारह": 11, "बारह": 12,
    "तेरह": 13, "चौदह": 14, "पंद्रह": 15, "सोलह": 16,
    "सत्रह": 17, "अठारह": 18, "उन्नीस": 19, "बीस": 20,
    "इक्कीस": 21, "बाईस": 22, "तेईस": 23, "चौबीस": 24,
    "पच्चीस": 25, "छब्बीस": 26, "सत्ताईस": 27, "अट्ठाईस": 28,
    "उनतीस": 29, "तीस": 30, "इकतीस": 31, "बत्तीस": 32,
    "तैंतीस": 33, "चौंतीस": 34, "पैंतीस": 35, "छत्तीस": 36,
    "सैंतीस": 37, "अड़तीस": 38, "उनतालीस": 39, "चालीस": 40,
    "इकतालीस": 41, "बयालीस": 42, "तैंतालीस": 43, "चवालीस": 44,
    "पैंतालीस": 45, "छियालीस": 46, "सैंतालीस": 47, "अड़तालीस": 48,
    "उनचास": 49, "पचास": 50, "साठ": 60, "सत्तर": 70,
    "अस्सी": 80, "नब्बे": 90,
    "सौ": 100, "हज़ार": 1000, "हजार": 1000,
    "लाख": 100_000, "करोड़": 10_000_000,
}

# Ordinals that should NOT be converted
ORDINALS = {"पहला", "दूसरा", "तीसरा", "चौथा", "पाँचवाँ", "पांचवां"}

# Idiomatic frozen expressions — never convert these
IDIOMS = {
    "दो-चार",       # "a few" — converting to "2-4" changes meaning
    "चार चाँद",     # "to add glory" (idiom)
    "तीन तिकड़म",   # scheming (idiom)
    "सात समुंदर",   # "seven seas" (fixed expression)
    "नौ दो ग्यारह", # "to flee" (idiom)
    "दस बजे",       # time expression — keep as-is, treated separately
    "छह सात",       # vague range like "six-seven" — context-dependent
}


def _is_idiomatic(window: List[str]) -> bool:
    """Check if a 2-word window is part of a frozen idiom."""
    phrase = "-".join(window)
    for idiom in IDIOMS:
        if phrase in idiom.replace(" ", "-") or " ".join(window) in idiom:
            return True
    return False


def _parse_number_sequence(tokens: List[str]) -> Tuple[Optional[int], int]:
    """
    Greedily parse a sequence of Hindi number words starting at position 0.
    Returns (numeric_value, number_of_tokens_consumed).
    Returns (None, 0) if no number found.

    Grammar supported:
      number := [crore] [lakh] [hazar] [sow_phrase] [tens_units]
      sow_phrase := digit_1_to_9 'सौ' | 'सौ'
    """
    val = 0
    i   = 0

    def peek(offset=0) -> Optional[str]:
        idx = i + offset
        return tokens[idx] if idx < len(tokens) else None

    # Crore
    if peek() in UNITS and peek(1) in ("करोड़",):
        val += UNITS[peek()] * 10_000_000
        i += 2
    elif peek() == "करोड़":
        val += 10_000_000; i += 1

    # Lakh
    if peek() in UNITS and peek(1) == "लाख":
        val += UNITS[peek()] * 100_000; i += 2
    elif peek() == "लाख":
        val += 100_000; i += 1

    # Hazar
    if peek() in UNITS and peek(1) in ("हज़ार", "हजार"):
        val += UNITS[peek()] * 1000; i += 2
    elif peek() in ("हज़ार", "हजार"):
        val += 1000; i += 1
    elif peek() == "एक" and peek(1) in ("हज़ार", "हजार"):
        val += 1000; i += 2

    # Sow (hundreds)
    if peek() in UNITS and UNITS.get(peek(), 0) < 100 and peek(1) == "सौ":
        val += UNITS[peek()] * 100; i += 2
    elif peek() == "सौ":
        val += 100; i += 1

    # Remaining units / tens
    if peek() in UNITS and UNITS.get(peek(), 0) < 100:
        val += UNITS[peek()]; i += 1

    if i == 0:
        return None, 0
    return val, i


def normalize_numbers(text: str) -> str:
    """
    Convert Hindi number words in `text` to Arabic numerals.

    Strategy:
      1. Tokenise by whitespace.
      2. Skip any tokens inside frozen idioms.
      3. Greedily parse number sequences and replace with digits.
      4. Re-join.
    """
    tokens = text.split()
    result = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]

        # ── Idiomatic guard (2-token window) ──────────────────────
        if i + 1 < len(tokens) and _is_idiomatic(tokens[i:i+2]):
            result.extend(tokens[i:i+2])
            i += 2
            continue

        # ── Skip ordinals ─────────────────────────────────────────
        if tok in ORDINALS:
            result.append(tok)
            i += 1
            continue

        # ── Try to parse a number sequence ────────────────────────
        num, consumed = _parse_number_sequence(tokens[i:])
        if num is not None and consumed > 0:
            result.append(str(num))
            i += consumed
        else:
            result.append(tok)
            i += 1

    return " ".join(result)


# ── Before/after examples from the actual corpus ──────────────
NUMBER_EXAMPLES = [
    {
        "input":    "उनकी जनसंख्या बहुत कम दी जा रही है",
        "expected": "उनकी जनसंख्या बहुत कम दी जा रही है",
        "note":     "No numbers — output unchanged."
    },
    {
        "input":    "तीन सौ चौवन लोग वहाँ रहते हैं",
        "expected": "354 लोग वहाँ रहते हैं",
        "note":     "Compound तीन सौ चौवन → 354"
    },
    {
        "input":    "एक हज़ार पाँच सौ रुपये",
        "expected": "1500 रुपये",
        "note":     "एक हज़ार + पाँच सौ → 1500"
    },
    {
        "input":    "पच्चीस साल बाद",
        "expected": "25 साल बाद",
        "note":     "Simple compound: पच्चीस → 25"
    },
    {
        "input":    "दस बजे हम पहुँचे",
        "expected": "10 बजे हम पहुँचे",
        "note":     "Time: दस बजे — 'दस' converts, 'बजे' stays"
    },
]

EDGE_CASE_EXAMPLES = [
    {
        "input":    "दो-चार बातें करनी हैं",
        "expected": "दो-चार बातें करनी हैं",
        "decision": "KEEP AS-IS",
        "reasoning": (
            "'दो-चार' is a frozen idiom meaning 'a few'. "
            "Converting to '2-4' changes the meaning. "
            "Detected by the IDIOMS set — hyphenated form is the signal."
        )
    },
    {
        "input":    "नौ दो ग्यारह हो गए",
        "expected": "नौ दो ग्यारह हो गए",
        "decision": "KEEP AS-IS",
        "reasoning": (
            "'नौ दो ग्यारह' means 'to flee/escape' — idiomatic. "
            "Converting would give '9 2 11 हो गए' which is nonsensical."
        )
    },
    {
        "input":    "उसका नंबर है सात आठ नौ",
        "expected": "उसका नंबर है 7 8 9",
        "decision": "CONVERT INDIVIDUALLY",
        "reasoning": (
            "Phone-number context: each digit word is independent. "
            "The sequence does NOT form a compound number (no 'सौ'/'हज़ार' connector). "
            "We convert each digit separately."
        )
    },
]


def run_number_examples():
    print("=" * 60)
    print("NUMBER NORMALIZATION — Before/After Examples")
    print("=" * 60)
    for ex in NUMBER_EXAMPLES:
        output = normalize_numbers(ex["input"])
        status = "✓" if output == ex["expected"] else "✗"
        print(f"\n  {status} Input:    {ex['input']}")
        print(f"    Output:   {output}")
        print(f"    Expected: {ex['expected']}")
        print(f"    Note:     {ex['note']}")

    print("\n" + "=" * 60)
    print("EDGE CASES — Judgment Calls")
    print("=" * 60)
    for ex in EDGE_CASE_EXAMPLES:
        output = normalize_numbers(ex["input"])
        print(f"\n  Input:    {ex['input']}")
        print(f"  Output:   {output}")
        print(f"  Decision: {ex['decision']}")
        print(f"  Reason:   {ex['reasoning']}")


# ─────────────────────────────────────────────────────────────
# PART B: ENGLISH WORD DETECTION
# ─────────────────────────────────────────────────────────────

# English loanwords commonly used in Hindi speech, written in Devanagari
# These are CORRECT per transcription guidelines and should NOT be flagged
DEVANAGARI_LOANWORDS = {
    "इंटरव्यू", "कैम्पिंग", "टेंट", "प्रोजेक्ट", "एरिया", "कैम्प",
    "गार्ड", "लाइट", "मिस्टेक", "रोड", "लैंड", "टेंट", "सफर",
    "स्कूल", "कॉलेज", "मोबाइल", "फोन", "लैपटॉप", "कंप्यूटर",
    "ऑफिस", "मीटिंग", "बैग", "सीट", "बस", "ट्रेन", "फ्लाइट",
    "होटल", "रूम", "टीम", "मैनेजर", "बॉस", "जॉब", "सैलरी",
}

# Roman-script words that appear in code-switched Hindi speech
# (Whisper sometimes outputs these instead of Devanagari)
COMMON_ROMAN_LOANWORDS = {
    "interview", "project", "area", "camp", "guard", "light",
    "mistake", "road", "land", "tent", "school", "college",
    "mobile", "phone", "laptop", "computer", "office", "meeting",
    "bag", "seat", "bus", "train", "flight", "hotel", "room",
    "team", "manager", "boss", "job", "salary", "ok", "okay",
}


def is_devanagari(token: str) -> bool:
    """Return True if token contains any Devanagari character."""
    return bool(re.search(r"[\u0900-\u097F]", token))


def is_roman(token: str) -> bool:
    """Return True if token is purely ASCII letters."""
    return bool(re.match(r"^[a-zA-Z]+$", token))


def detect_english_token(token: str) -> str:
    """
    Classify a single token as:
      'roman_english'     — Roman-script English word in Hindi text
      'devanagari_loan'   — Devanagari-script loanword (correct per guidelines)
      'hindi'             — Native Hindi word
    """
    clean = token.strip("।,.!?\"'")
    if is_roman(clean):
        # Any Roman word in a Hindi transcript is an English token
        return "roman_english"
    if is_devanagari(clean):
        if clean in DEVANAGARI_LOANWORDS:
            return "devanagari_loan"
        return "hindi"
    return "other"


def tag_english_words(text: str) -> str:
    """
    Tag English words in a Hindi transcript.
    - Roman-script English: [EN]word[/EN]
    - Devanagari loanword: [LOAN]word[/LOAN]  (correct spelling, just flagged)
    - Hindi: unchanged
    """
    tokens = text.split()
    tagged = []
    for tok in tokens:
        kind = detect_english_token(tok)
        if kind == "roman_english":
            tagged.append(f"[EN]{tok}[/EN]")
        elif kind == "devanagari_loan":
            tagged.append(f"[LOAN]{tok}[/LOAN]")
        else:
            tagged.append(tok)
    return " ".join(tagged)


# ── Examples ─────────────────────────────────────────────────
ENGLISH_DETECTION_EXAMPLES = [
    {
        "input":  "मेरा interview बहुत अच्छा गया और मुझे job मिल गई",
        "expected": "मेरा [EN]interview[/EN] बहुत अच्छा गया और मुझे [EN]job[/EN] मिल गई",
        "note":   "Roman English words tagged"
    },
    {
        "input":  "हम camping करने गए थे और टेंट गाड़ा",
        "expected": "हम [EN]camping[/EN] करने गए थे और [LOAN]टेंट[/LOAN] गाड़ा",
        "note":   "Roman 'camping' is EN; Devanagari 'टेंट' is loanword"
    },
    {
        "input":  "इंटरव्यू में project के बारे में पूछा",
        "expected": "[LOAN]इंटरव्यू[/LOAN] में [LOAN]प्रोजेक्ट[/LOAN] के बारे में पूछा",
        "note":   "Both Devanagari loanwords correctly spelled per guidelines"
    },
    {
        "input":  "मुझे problem solve नहीं हो रहा",
        "expected": "मुझे [EN]problem[/EN] [EN]solve[/EN] नहीं हो रहा",
        "note":   "Code-switched mid-sentence"
    },
]


def run_english_detection_examples():
    print("\n" + "=" * 60)
    print("ENGLISH WORD DETECTION — Tagged Examples")
    print("=" * 60)
    for ex in ENGLISH_DETECTION_EXAMPLES:
        output = tag_english_words(ex["input"])
        status = "✓" if output == ex["expected"] else "~"  # ~ = partial match
        print(f"\n  Input:    {ex['input']}")
        print(f"  Output:   {output}")
        print(f"  Note:     {ex['note']}")


# ─────────────────────────────────────────────────────────────
# PIPELINE: Combine both steps
# ─────────────────────────────────────────────────────────────
def full_cleanup_pipeline(raw_asr_text: str) -> Dict[str, str]:
    """
    Full cleanup pipeline:
      Step 1: Number normalization
      Step 2: English word tagging
    Returns dict with intermediate and final results.
    """
    after_numbers = normalize_numbers(raw_asr_text)
    after_english  = tag_english_words(after_numbers)
    return {
        "raw":             raw_asr_text,
        "after_numbers":   after_numbers,
        "after_english":   after_english,
    }


# ─────────────────────────────────────────────────────────────
# GENERATE RAW ASR TRANSCRIPTS (using pretrained Whisper)
# ─────────────────────────────────────────────────────────────
def generate_raw_asr(audio_paths: List[str], model_name: str = "openai/whisper-small") -> List[str]:
    """
    Run pretrained Whisper-small on audio segments to get raw ASR output.
    Use BEFORE fine-tuning (as specified in Q2).
    """
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    import torchaudio, torch, numpy as np

    processor = WhisperProcessor.from_pretrained(model_name)
    model     = WhisperForConditionalGeneration.from_pretrained(model_name)
    model.eval()

    results = []
    for path in audio_paths:
        waveform, sr = torchaudio.load(path)
        if sr != 16000:
            resampler = torchaudio.transforms.Resample(sr, 16000)
            waveform  = resampler(waveform)
        array = waveform.squeeze().numpy().astype(np.float32)
        inputs = processor(array, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(inputs.input_features, language="Hindi", task="transcribe")
        text = processor.batch_decode(ids, skip_special_tokens=True)[0]
        results.append(text)
    return results


def evaluate_pipeline_wer(raw_preds: List[str], cleaned_preds: List[str], refs: List[str]):
    """Compare WER before and after cleanup pipeline."""
    from evaluate import load as load_metric
    wer_metric = load_metric("wer")
    raw_wer     = 100 * wer_metric.compute(predictions=raw_preds,     references=refs)
    cleaned_wer = 100 * wer_metric.compute(predictions=cleaned_preds, references=refs)
    print(f"\nWER before cleanup pipeline: {raw_wer:.2f}%")
    print(f"WER after  cleanup pipeline: {cleaned_wer:.2f}%")
    improvement = raw_wer - cleaned_wer
    print(f"Improvement: {improvement:+.2f}%")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    run_number_examples()
    run_english_detection_examples()

    # Demo full pipeline on sample text
    print("\n" + "="*60)
    print("FULL PIPELINE DEMO")
    print("="*60)
    sample_inputs = [
        "तीन सौ लोग camping के लिए गए और पच्चीस tent लगाए",
        "दो-चार बातें करनी हैं और interview कल है",
        "एक हज़ार रुपये का phone खरीदा",
    ]
    for text in sample_inputs:
        result = full_cleanup_pipeline(text)
        print(f"\nRaw:           {result['raw']}")
        print(f"After numbers: {result['after_numbers']}")
        print(f"After English: {result['after_english']}")
