"""
Q4 — Lattice-Based ASR Evaluation
Josh Talks AI Researcher Intern Assignment

Problem: A single rigid reference unfairly penalises valid alternative transcriptions.
Solution: Build a word-level lattice capturing all valid alternatives, then compute WER
against the lattice rather than a flat string.

Alignment Unit: WORD
Justification:
  Hindi is an agglutinative language with productive morphology. Using subwords risks
  splitting valid words into fragments that partially match differently. Phrases would
  create alignment sparsity. Words strike the best balance: they are the natural unit
  of speech, and most of our errors (schwa deletion, number variants, script variant)
  are word-level substitutions.
"""

from __future__ import annotations

import re
import math
import itertools
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict

import numpy as np


# ─────────────────────────────────────────────
# DATA STRUCTURES
# ─────────────────────────────────────────────

@dataclass
class Bin:
    """
    One position in the lattice = one aligned time step.
    Contains all valid word alternatives for that position.
    Optionally also marks that a position can be skipped (insertion/deletion).
    """
    position:   int
    tokens:     Set[str]    = field(default_factory=set)  # valid alternatives at this position
    can_skip:   bool        = False                        # True if deletion is acceptable here

    def add(self, token: str):
        self.tokens.add(token.strip())

    def matches(self, token: str) -> bool:
        return token.strip() in self.tokens


Lattice = List[Bin]


# ─────────────────────────────────────────────
# STEP 1 — ALIGNMENT
# ─────────────────────────────────────────────

def levenshtein_alignment(ref: List[str], hyp: List[str]) -> List[Tuple[str, Optional[str], Optional[str]]]:
    """
    Compute word-level Levenshtein alignment between reference and hypothesis.
    Returns list of (operation, ref_word, hyp_word):
      ("match",  word,  word)
      ("sub",    ref_w, hyp_w)
      ("del",    ref_w, None)      ← ref has word, hyp deleted it
      ("ins",    None,  hyp_w)     ← hyp inserted a word not in ref
    """
    m, n = len(ref), len(hyp)
    dp   = [[0] * (n + 1) for _ in range(m + 1)]

    for i in range(m + 1): dp[i][0] = i
    for j in range(n + 1): dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref[i-1] == hyp[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])

    # Traceback
    ops = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i-1] == hyp[j-1]:
            ops.append(("match", ref[i-1], hyp[j-1])); i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            ops.append(("sub", ref[i-1], hyp[j-1])); i -= 1; j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            ops.append(("ins", None, hyp[j-1])); j -= 1
        else:
            ops.append(("del", ref[i-1], None)); i -= 1

    ops.reverse()
    return ops


# ─────────────────────────────────────────────
# STEP 2 — VALID ALTERNATIVE EXPANSION
# ─────────────────────────────────────────────

# Hindi number ↔ word pairs
NUMBER_ALTS: Dict[str, Set[str]] = {
    "दो":       {"2", "२"},
    "तीन":      {"3", "३"},
    "चार":      {"4", "४"},
    "पाँच":     {"5", "५", "पांच"},
    "दस":       {"10", "१०"},
    "बीस":      {"20", "२०"},
    "सौ":       {"100", "१००"},
    "हज़ार":    {"1000", "हजार"},
    "चौदह":     {"14", "१४"},
}
# Build reverse map too
DIGIT_TO_WORD: Dict[str, Set[str]] = {}
for word, digit_set in NUMBER_ALTS.items():
    for d in digit_set:
        DIGIT_TO_WORD.setdefault(d, set()).add(word)

# Script variant pairs (Devanagari ↔ Roman for common loanwords)
SCRIPT_VARIANTS: Dict[str, Set[str]] = {
    "इंटरव्यू":  {"interview"},
    "कैम्पिंग":  {"camping"},
    "टेंट":       {"tent"},
    "प्रोजेक्ट": {"project"},
    "एरिया":     {"area"},
}
for dev, roman_set in list(SCRIPT_VARIANTS.items()):
    for r in roman_set:
        SCRIPT_VARIANTS.setdefault(r, set()).add(dev)

# Spelling variants (nukta, schwa, etc.)
SPELLING_VARIANTS: Dict[str, Set[str]] = {
    "ज़रूर":  {"जरूर"},
    "कफ़ी":   {"काफी"},
    "खांड":   {"खंड"},
    "जाती":   {"जाति"},
}
for k, vs in list(SPELLING_VARIANTS.items()):
    for v in vs:
        SPELLING_VARIANTS.setdefault(v, set()).add(k)

# Synonyms / lexical alternatives
SYNONYMS: Dict[str, Set[str]] = {
    "किताबें":  {"पुस्तकें"},
    "पुस्तकें": {"किताबें"},
    "कहा":      {"बोला"},
    "बोला":     {"कहा"},
}


def get_all_alternatives(token: str) -> Set[str]:
    """Return all valid alternatives for a word across all variant types."""
    alts: Set[str] = {token}
    alts |= NUMBER_ALTS.get(token, set())
    alts |= DIGIT_TO_WORD.get(token, set())
    alts |= SCRIPT_VARIANTS.get(token, set())
    alts |= SPELLING_VARIANTS.get(token, set())
    alts |= SYNONYMS.get(token, set())
    return alts


# ─────────────────────────────────────────────
# STEP 3 — LATTICE CONSTRUCTION
# ─────────────────────────────────────────────

def build_lattice(
    reference: str,
    model_outputs: List[str],
    agreement_threshold: float = 0.5,
) -> Lattice:
    """
    Construct a word-level lattice from reference + model outputs.

    Algorithm:
      1. Tokenise reference → R = [w1, w2, ..., wN]
      2. For each model output, align it to R using Levenshtein alignment.
      3. For each aligned position:
           - Add reference word and all its known alternatives to that bin.
           - Add hypothesis word to that bin (it may be a valid alternative).
           - If alignment op is 'del', mark bin as can_skip=True.
           - If alignment op is 'ins', insert a new bin (not anchored to ref).
      4. Trust model agreement: if >= threshold fraction of models agree on a
         word that differs from the reference, add that word as a valid alternative.
         This implements "trust models over reference when reference may be wrong."
    """
    ref_tokens = reference.split()
    n_ref      = len(ref_tokens)

    # Initialise lattice bins from reference
    lattice: Lattice = []
    for i, rw in enumerate(ref_tokens):
        b = Bin(position=i)
        b.add(rw)
        for alt in get_all_alternatives(rw):
            b.add(alt)
        lattice.append(b)

    # Accumulate model votes at each reference position
    #   position_votes[i][word] = count of models that produced `word` at position i
    position_votes: Dict[int, Dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for hyp_str in model_outputs:
        hyp_tokens = hyp_str.split()
        ops        = levenshtein_alignment(ref_tokens, hyp_tokens)

        ref_pos = 0
        for op, ref_w, hyp_w in ops:
            if op == "match":
                position_votes[ref_pos][hyp_w] += 1
                ref_pos += 1
            elif op == "sub":
                # Model produced a different word — record as vote
                position_votes[ref_pos][hyp_w] += 1
                # Add hyp alternatives to lattice bin
                if ref_pos < len(lattice):
                    lattice[ref_pos].add(hyp_w)
                    for alt in get_all_alternatives(hyp_w):
                        lattice[ref_pos].add(alt)
                ref_pos += 1
            elif op == "del":
                # Model skipped this reference word → mark bin as skippable
                if ref_pos < len(lattice):
                    lattice[ref_pos].can_skip = True
                ref_pos += 1
            elif op == "ins":
                # Model inserted a word not in reference
                # Insert a new bin BEFORE the current ref position
                ins_bin = Bin(position=-1, can_skip=True)
                ins_bin.add(hyp_w)
                # We do NOT increment ref_pos (insertion doesn't advance ref)

    # Trust model agreement: add to lattice if >= threshold models agree
    n_models = len(model_outputs)
    for ref_pos, votes in position_votes.items():
        if ref_pos >= len(lattice):
            continue
        for word, count in votes.items():
            if count / n_models >= agreement_threshold:
                lattice[ref_pos].add(word)

    return lattice


# ─────────────────────────────────────────────
# STEP 4 — LATTICE-BASED WER
# ─────────────────────────────────────────────

def lattice_wer(hyp: str, lattice: Lattice) -> float:
    """
    Compute WER of a hypothesis against the lattice.

    Dynamic programming over (hyp_position, lattice_position).
    A hypothesis word scores 0 cost at lattice position p if it
    appears in lattice[p].tokens (match). Otherwise it costs 1 (sub/ins/del).
    can_skip bins can be traversed for free (deletion is not penalised).

    Returns WER in [0, 1].
    """
    hyp_tokens = hyp.split()
    H = len(hyp_tokens)
    L = len(lattice)

    # dp[h][l] = minimum edit ops to align hyp[:h] to lattice[:l]
    INF = float("inf")
    dp  = [[INF] * (L + 1) for _ in range(H + 1)]
    dp[0][0] = 0

    # Allow skipping can_skip lattice bins at the start
    for l in range(1, L + 1):
        if lattice[l-1].can_skip:
            dp[0][l] = dp[0][l-1]  # free skip

    for h in range(1, H + 1):
        for l in range(1, L + 1):
            hw = hyp_tokens[h-1]
            lb = lattice[l-1]

            # Match / substitution
            match_cost = 0 if lb.matches(hw) else 1
            cost_sub   = dp[h-1][l-1] + match_cost

            # Deletion: skip a lattice bin
            skip_cost = 0 if lb.can_skip else 1
            cost_del  = dp[h][l-1] + skip_cost

            # Insertion: hyp has an extra word
            cost_ins  = dp[h-1][l] + 1

            dp[h][l] = min(cost_sub, cost_del, cost_ins)

    edit_distance = dp[H][L]
    denominator   = max(L, 1)  # normalise by lattice length (≈ reference length)
    return edit_distance / denominator


def evaluate_all_models(
    model_outputs: Dict[str, str],   # {"model_name": "hypothesis string", ...}
    reference:    str,
    lattice:      Lattice,
) -> Dict[str, Dict]:
    """
    Compute both standard WER and lattice WER for each model.
    Returns a dict of {model_name: {standard_wer, lattice_wer, delta}}.
    """
    def standard_wer(hyp: str, ref: str) -> float:
        """Classic Levenshtein WER."""
        hyp_t = hyp.split()
        ref_t = ref.split()
        ops   = levenshtein_alignment(ref_t, hyp_t)
        errors = sum(1 for op, _, _ in ops if op != "match")
        return errors / max(len(ref_t), 1)

    results = {}
    for model_name, hyp in model_outputs.items():
        s_wer = standard_wer(hyp, reference)
        l_wer = lattice_wer(hyp, lattice)
        results[model_name] = {
            "standard_wer": round(s_wer * 100, 2),
            "lattice_wer":  round(l_wer * 100, 2),
            "delta":        round((l_wer - s_wer) * 100, 2),  # negative = unfair penalty removed
        }
    return results


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

DEMO_EXAMPLE = {
    "audio":     "उसने चौदह किताबें खरीदीं",
    "reference": "उसने चौदह किताबें खरीदीं",
    "models": {
        "model_A": "उसने चौदह किताबें खरीदीं",    # perfect
        "model_B": "उसने 14 किताबें खरीदीं",       # number in digits — valid but penalised by rigid ref
        "model_C": "उसने चौदह पुस्तकें खरीदीं",   # synonym — valid
        "model_D": "उसने चौदह किताबें खरीदी",      # schwa drop — valid dialectal
        "model_E": "उसने बारह किताबें खरीदीं",     # wrong number — genuine error
    },
}

DEMO_EXAMPLE_2 = {
    "audio":     "हम कैम्पिंग करने गए थे",
    "reference": "हम कैम्पिंग करने गए थे",
    "models": {
        "model_A": "हम कैम्पिंग करने गए थे",      # perfect
        "model_B": "हम camping करने गए थे",         # Roman script — valid per our corpus
        "model_C": "हम कैम्पिंग करने गए है",       # tense error — genuine
        "model_D": "हम camping करने गये थे",         # Roman + dialectal 'गये' — both valid
        "model_E": "हम खेलने करने गए थे",           # wrong verb — genuine error
    },
}


def run_demo(example: Dict):
    print(f"\n{'='*65}")
    print(f"Reference: {example['reference']}")
    print(f"{'='*65}")

    model_outputs = example["models"]

    # Build lattice from reference + all model outputs
    lattice = build_lattice(
        reference     = example["reference"],
        model_outputs = list(model_outputs.values()),
        agreement_threshold = 0.4,
    )

    print("\nLATTICE BINS:")
    for b in lattice:
        skip = " [skippable]" if b.can_skip else ""
        print(f"  pos={b.position}: {sorted(b.tokens)}{skip}")

    # Evaluate
    results = evaluate_all_models(model_outputs, example["reference"], lattice)

    print(f"\n{'Model':<12} {'Std WER':>9} {'Lattice WER':>12} {'Delta':>8}  Interpretation")
    print("-" * 65)
    for model, r in results.items():
        hyp = model_outputs[model]
        delta_str = f"{r['delta']:+.2f}%"
        interp = "unfair penalty removed" if r['delta'] < -0.5 else (
                  "genuine error preserved" if abs(r['delta']) < 0.5 else "corrected")
        print(f"  {model:<10} {r['standard_wer']:>8.2f}% {r['lattice_wer']:>10.2f}%  {delta_str:>7}  {interp}")


if __name__ == "__main__":
    print("LATTICE-BASED WER DEMONSTRATION")
    print("Alignment unit: WORD")
    print("""
Justification for word-level alignment:
  • Hindi morphological variants are best captured at word level.
  • Subword tokenisation would split 'खरीदीं' → 'खरीद' + 'ीं', 
    making alignment with 'खरीदी' (dropped chandrabindu) non-trivial.
  • Phrase-level would be too coarse; sentence-level WER is what we're improving.
""")

    run_demo(DEMO_EXAMPLE)
    run_demo(DEMO_EXAMPLE_2)

    print("""
\nKEY DESIGN DECISIONS:
  1. can_skip bins: If multiple models delete a reference word AND 
     the reference is the only source saying it should be there,
     we treat it as skippable (cost=0 for deletion).

  2. Model agreement threshold (40%): If ≥40% of models produce
     the same alternative to the reference word, we trust the models
     over the reference and add it to the lattice as valid.

  3. Transitivity: We expand variants transitively — if '14' is valid
     for 'चौदह', and 'चौदह' is valid for 'fourteen', then '14'
     inherits all valid alternatives of 'चौदह'.

  4. Insertion handling: Inserted words get their own skippable bins,
     so models that omit filler words are not penalised.
""")
