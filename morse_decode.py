import argparse
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict, Optional

# ==========================
# Morse table (A-Z)
# ==========================
MORSE_TABLE: Dict[str, str] = {
    "A": ".-",   "B": "-...", "C": "-.-.", "D": "-..",  "E": ".",
    "F": "..-.", "G": "--.",  "H": "....", "I": "..",   "J": ".---",
    "K": "-.-",  "L": ".-..", "M": "--",   "N": "-.",   "O": "---",
    "P": ".--.", "Q": "--.-", "R": ".-.",  "S": "...",  "T": "-",
    "U": "..-",  "V": "...-", "W": ".--",  "X": "-..-", "Y": "-.--",
    "Z": "--.."
}
CODE_TO_LETTER: Dict[str, str] = {v: k for k, v in MORSE_TABLE.items()}


# ==========================
# I/O
# ==========================
def load_te_csv(path: str) -> np.ndarray:
    """
    Read a CSV with at least 2 columns (dot, dash) of 0/1 per timestep.
    Returns int array of shape (T, 2).
    """
    df = pd.read_csv(path)
    cols = list(df.columns)
    if len(cols) < 2:
        raise ValueError("CSV requires at least two columns (dot, dash).")
    arr = df[[cols[0], cols[1]]].fillna(0).astype(int).values
    return arr


# ==========================
# RLE helpers
# ==========================
def run_length_encode_flags(flags: np.ndarray) -> List[Tuple[str, int]]:
    """
    RLE for boolean flags array. Returns list of ('beep'|'gap', length).
    """
    if flags.size == 0:
        return []
    rle: List[Tuple[str, int]] = []
    cur = bool(flags[0])
    cnt = 1
    for v in flags[1:]:
        v = bool(v)
        if v == cur:
            cnt += 1
        else:
            rle.append(("beep" if cur else "gap", cnt))
            cur = v
            cnt = 1
    rle.append(("beep" if cur else "gap", cnt))
    return rle


def run_length_encode_states(states: List[str]) -> List[Tuple[str, int]]:
    """
    RLE for string states. Returns list of (state, length).
    """
    if not states:
        return []
    rle: List[Tuple[str, int]] = []
    cur = states[0]
    cnt = 1
    for s in states[1:]:
        if s == cur:
            cnt += 1
        else:
            rle.append((cur, cnt))
            cur = s
            cnt = 1
    rle.append((cur, cnt))
    return rle


# ==========================
# Clustering 1D lengths into short(dot) vs long(dash)
# We avoid external deps. Implement simple 1D k-means (k=2) with robust fallbacks.
# ==========================
def kmeans_1d_threshold(lengths: List[int]) -> Tuple[float, float, float, float]:
    """
    Split lengths into two clusters via simple 1D k-means (k=2).
    Returns (threshold, c_small, c_large, ratio = c_large / max(c_small,1e-6))
    """
    x = np.asarray(lengths, dtype=float)
    if x.size == 0:
        return 1.0, 1.0, 3.0, 3.0  # default
    if x.size == 1:
        v = float(x[0])
        # assume dash ~ 3T, dot ~ 1T, pick threshold midway
        return 2.0 * v, v, 3.0 * v, 3.0

    # initial centers
    c1 = np.percentile(x, 25)
    c2 = np.percentile(x, 75)
    if c1 == c2:
        c1 = float(np.min(x))
        c2 = float(np.max(x))
        if c1 == c2:
            # all same
            v = c1
            return 2.0 * v, v, 3.0 * v, 3.0

    for _ in range(30):
        # assign
        d1 = np.abs(x - c1)
        d2 = np.abs(x - c2)
        lab = (d2 < d1).astype(int)  # 0 -> near c1, 1 -> near c2
        if np.all(lab == 0) or np.all(lab == 1):
            # empty cluster, split around median
            m = np.median(x)
            lab = (x > m).astype(int)
        new_c1 = float(np.mean(x[lab == 0])) if np.any(lab == 0) else c1
        new_c2 = float(np.mean(x[lab == 1])) if np.any(lab == 1) else c2
        if abs(new_c1 - c1) < 1e-6 and abs(new_c2 - c2) < 1e-6:
            c1, c2 = new_c1, new_c2
            break
        c1, c2 = new_c1, new_c2

    c_small, c_large = (c1, c2) if c1 <= c2 else (c2, c1)
    thr = 0.5 * (c_small + c_large)
    ratio = c_large / max(c_small, 1e-6)
    return thr, c_small, c_large, ratio


def largest_gap_threshold(lengths: List[int]) -> float:
    """
    Fallback: sort unique lengths, choose threshold at largest jump.
    """
    if not lengths:
        return 1.0
    uniq = np.unique(lengths)
    if uniq.size == 1:
        return float(uniq[0]) * 1.5
    diffs = np.diff(uniq.astype(float))
    i = int(np.argmax(diffs))
    return float(0.5 * (uniq[i] + uniq[i + 1]))


# ==========================
# Gap thresholds
# letter gap ~ 3T, word gap ~ 7T where T ~ dot length
# ==========================
def compute_gap_thresholds(T: float, gap_eps: float = 0.5) -> Tuple[float, float]:
    letter_gap_threshold = (3.0 - gap_eps) * T
    word_gap_threshold = (7.0 - gap_eps) * T
    return letter_gap_threshold, word_gap_threshold

def compute_gap_thresholds_adaptive(gap_lengths: List[int], T: Optional[float] = None) -> Tuple[float, float]:
    """
    Infer letter/word gap thresholds directly from the gap length distribution.
    Heuristic: sort unique gap lengths and choose the two largest jumps as boundaries.
    Fallback to 3T/7T if not enough signal.
    """
    if not gap_lengths:
        if T is None:
            return np.nan, np.nan
        return compute_gap_thresholds(T)

    uniq = np.unique(np.asarray(gap_lengths, dtype=float))
    if uniq.size < 3:
        # Not enough unique gaps to infer both thresholds robustly
        if T is None:
            # Coarse percentiles fallback
            letter = float(np.percentile(gap_lengths, 75))
            word = float(np.percentile(gap_lengths, 90))
            if letter >= word:
                word = letter * 2.0
            return letter, word
        return compute_gap_thresholds(T)

    diffs = np.diff(uniq)
    if diffs.size < 2:
        if T is None:
            letter = float(np.percentile(gap_lengths, 75))
            word = float(np.percentile(gap_lengths, 90))
            if letter >= word:
                word = letter * 2.0
            return letter, word
        return compute_gap_thresholds(T)

    # indices of two largest jumps
    idxs = np.argsort(diffs)[-2:]
    idxs.sort()
    thr1 = 0.5 * (uniq[idxs[0]] + uniq[idxs[0] + 1])
    thr2 = 0.5 * (uniq[idxs[1]] + uniq[idxs[1] + 1])
    letter_thr, word_thr = (thr1, thr2) if thr1 < thr2 else (thr2, thr1)
    return float(letter_thr), float(word_thr)

# ==========================
# Decoders
# ==========================
def decode_auto(arr: np.ndarray, gap_eps: float = 0.5, min_beep_len: int = 1,
                prefix_greedy: bool = False,
                debug: bool = True) -> Tuple[str, Dict[str, float]]:
    """
    Auto mode (improved):
    - Derive state sequence: 'dot'/'dash'/'gap' from one-hot columns.
    - RLE over states to get per-beep lengths (both columns), ignoring tiny blips.
    - Cluster all beep lengths into short vs long via 1D k-means (k=2) or largest-gap fallback.
      Classify '.' if length<=thr, '-' otherwise (ignoring which column was active).
    - Estimate T as the median of lengths classified as '.'; fallback to min center if none.
    - Compute letter/word gap thresholds adaptively from the empirical gap-length distribution.
    - Decode letters and words using the adaptive thresholds.
    - Optional: prefix_greedy=True enables prefix-aware greedy segmentation when gaps are unreliable.
    """
    states = to_state_sequence_onehot(arr)
    rle_states = run_length_encode_states(states)

    beep_lengths = [l for st, l in rle_states if st in ("dot", "dash") and l >= min_beep_len]
    gap_lengths = [l for st, l in rle_states if st == "gap"]

    thr, c_small, c_large, ratio = kmeans_1d_threshold(beep_lengths)
    if ratio < 1.5:
        thr2 = largest_gap_threshold(beep_lengths)
        n_dot_guess = sum(1 for l in beep_lengths if l <= thr2)
        n_dash_guess = len(beep_lengths) - n_dot_guess
        if min(n_dot_guess, n_dash_guess) > 0:
            thr = thr2

    dot_lengths = [l for l in beep_lengths if l <= thr]
    dash_lengths = [l for l in beep_lengths if l > thr]

    if dot_lengths:
        T = float(np.median(dot_lengths))
    elif beep_lengths:
        T = float(min(c_small, c_large))
    else:
        T = 1.0

    # Adaptive gap thresholds
    letter_gap_threshold, word_gap_threshold = compute_gap_thresholds_adaptive(gap_lengths, T=T)
    # Fallback if adaptive thresholds look invalid
    if not np.isfinite(letter_gap_threshold) or not np.isfinite(word_gap_threshold) or letter_gap_threshold >= word_gap_threshold:
        letter_gap_threshold, word_gap_threshold = compute_gap_thresholds(T, gap_eps)

    # Code dictionaries for prefix-aware segmentation
    code_set = set(CODE_TO_LETTER.keys())
    prefix_set = set()
    for c in code_set:
        for k in range(1, len(c) + 1):
            prefix_set.add(c[:k])
    max_letter_len = max((len(c) for c in code_set), default=4)

    letters: List[str] = []
    words: List[str] = []
    current_code: List[str] = []

    for st, l in rle_states:
        if st in ("dot", "dash"):
            if l < min_beep_len:
                continue
            sym = "." if l <= thr else "-"
            if prefix_greedy:
                # Prefix-aware greedy extension with max-length guard
                candidate = "".join(current_code + [sym])
                if candidate in prefix_set and len(candidate) <= max_letter_len:
                    current_code.append(sym)
                else:
                    # cannot extend; try flushing previous as a valid letter
                    prev = "".join(current_code)
                    if prev in CODE_TO_LETTER:
                        letters.append(CODE_TO_LETTER[prev])
                        current_code = [sym]
                        if "".join(current_code) not in prefix_set:
                            letters.append("?")
                            current_code = []
                    else:
                        if prev:
                            letters.append("?")
                        current_code = [sym]
                        if "".join(current_code) not in prefix_set:
                            letters.append("?")
                            current_code = []
                # proactive flush when reaching max length and forming a valid letter
                if len(current_code) >= max_letter_len:
                    code_str = "".join(current_code)
                    if code_str in CODE_TO_LETTER:
                        letters.append(CODE_TO_LETTER[code_str])
                        current_code = []
            else:
                # Simple accumulate; rely on gap thresholds to split letters/words
                current_code.append(sym)
        elif st == "gap":
            if l >= word_gap_threshold:
                if current_code:
                    code_str = "".join(current_code)
                    letters.append(CODE_TO_LETTER.get(code_str, "?"))
                    current_code = []
                if letters:
                    words.append("".join(letters))
                    letters = []
            elif l >= letter_gap_threshold:
                if current_code:
                    code_str = "".join(current_code)
                    letters.append(CODE_TO_LETTER.get(code_str, "?"))
                    current_code = []
        else:
            # unknown -> ignore (treat as intra-letter noise)
            pass

    if current_code:
        code_str = "".join(current_code)
        letters.append(CODE_TO_LETTER.get(code_str, "?"))
    if letters:
        words.append("".join(letters))

    text = " ".join(words).strip()

    info = {
        "n_timesteps": float(arr.shape[0]),
        "n_rle_segments": float(len(rle_states)),
        "n_beeps": float(len(beep_lengths)),
        "thr_beep": float(thr),
        "dot_median": float(np.median(dot_lengths)) if dot_lengths else np.nan,
        "dash_median": float(np.median(dash_lengths)) if dash_lengths else np.nan,
        "beep_ratio_c_large_over_small": float(ratio),
        "gap_median": float(np.median(gap_lengths)) if gap_lengths else np.nan,
        "T_est": float(T),
        "letter_gap_thr": float(letter_gap_threshold),
        "word_gap_thr": float(word_gap_threshold),
        "n_dot": float(len(dot_lengths)),
        "n_dash": float(len(dash_lengths)),
    }
    if debug:
        print("==== Decode Report (AUTO) ====")
        print(f"Timesteps: {arr.shape[0]} | RLE segments: {len(rle_states)}")
        print(f"Beeps: {len(beep_lengths)} | Dot count: {len(dot_lengths)} | Dash count: {len(dash_lengths)}")
        print(f"Beep length clustering: c_small={c_small:.3f}, c_large={c_large:.3f}, thr={thr:.3f}, ratio={ratio:.3f}")
        print(f"T (dot median): {T:.3f} | gap median: {np.median(gap_lengths) if gap_lengths else 'N/A'}")
        print(f"Letter gap thr (adaptive): {letter_gap_threshold:.3f} | Word gap thr (adaptive): {word_gap_threshold:.3f}")
        print(f"Decoded text: {text}")
    return text, info

def to_state_sequence_onehot(arr: np.ndarray) -> List[str]:
    """
    Convert (dot,dash) one-hot pairs to states: 'dot' | 'dash' | 'gap' | 'unknown'
    """
    states: List[str] = []
    for d, a in arr:
        if d == 1 and a == 0:
            states.append("dot")
        elif d == 0 and a == 1:
            states.append("dash")
        elif d == 0 and a == 0:
            states.append("gap")
        else:
            # unexpected (1,1) -> treat as 'dot'/'dash' boundary noise; mark as 'beep'
            # but for onehot mode we keep 'unknown' to ignore
            states.append("unknown")
    return states


def decode_onehot(arr: np.ndarray, gap_eps: float = 0.5, debug: bool = True) -> Tuple[str, Dict[str, float]]:
    """
    One-hot mode (original logic):
    - Use column semantics to decide dot/dash at each timestep.
    - RLE over 'dot'/'dash'/'gap', then map dot->'.', dash->'-' regardless of beep length.
    - T estimated from dot or dash lengths for gap splitting only.
    """
    states = to_state_sequence_onehot(arr)
    rle = run_length_encode_states(states)

    dot_len = [l for st, l in rle if st == "dot"]
    dash_len = [l for st, l in rle if st == "dash"]
    gap_len = [l for st, l in rle if st == "gap"]

    if len(dot_len) > 0:
        T = float(np.median(dot_len))
    elif len(dash_len) > 0:
        T = float(np.median(dash_len)) / 3.0
    else:
        T = 1.0

    letter_gap_threshold, word_gap_threshold = compute_gap_thresholds(T, gap_eps)

    letters: List[str] = []
    words: List[str] = []
    current_code: List[str] = []

    for st, l in rle:
        if st == "dot":
            current_code.append(".")
        elif st == "dash":
            current_code.append("-")
        elif st == "gap":
            if l >= word_gap_threshold:
                if current_code:
                    code_str = "".join(current_code)
                    letters.append(CODE_TO_LETTER.get(code_str, "?"))
                    current_code = []
                if letters:
                    words.append("".join(letters))
                    letters = []
            elif l >= letter_gap_threshold:
                if current_code:
                    code_str = "".join(current_code)
                    letters.append(CODE_TO_LETTER.get(code_str, "?"))
                    current_code = []
        else:
            # unknown -> ignore
            pass

    if current_code:
        code_str = "".join(current_code)
        letters.append(CODE_TO_LETTER.get(code_str, "?"))
    if letters:
        words.append("".join(letters))

    text = " ".join(words).strip()
    info = {
        "n_timesteps": float(arr.shape[0]),
        "n_rle_segments": float(len(rle)),
        "dot_median": float(np.median(dot_len)) if dot_len else np.nan,
        "dash_median": float(np.median(dash_len)) if dash_len else np.nan,
        "gap_median": float(np.median(gap_len)) if gap_len else np.nan,
        "T_est": float(T),
        "letter_gap_thr": float(letter_gap_threshold),
        "word_gap_thr": float(word_gap_threshold),
    }
    if debug:
        print("==== Decode Report (ONEHOT) ====")
        print(f"Timesteps: {arr.shape[0]} | RLE segments: {len(rle)}")
        print(f"dot median: {np.median(dot_len) if dot_len else 'N/A'} | dash median: {np.median(dash_len) if dash_len else 'N/A'}")
        print(f"T: {T:.3f} | gap median: {np.median(gap_len) if gap_len else 'N/A'}")
        print(f"Letter gap thr: {letter_gap_threshold:.3f} | Word gap thr: {word_gap_threshold:.3f}")
        print(f"Decoded text: {text}")
    return text, info


def decode_tokens(arr: np.ndarray, debug: bool = True) -> Tuple[str, Dict[str, float]]:
    """
    Tokens mode:
    - Treat each row as a discrete token: dot (1,0), dash (0,1), or gap (0,0).
    - Ignore durations; append one '.' or '-' per contiguous run of dot/dash.
    - Any gap run length >=1 ends a letter; gap length >=3 ends a word.
      This matches datasets that are symbolized (not time-accurate) where a single 0-row
      is the letter separator and multiple 0-rows indicate larger gaps.
    """
    states = to_state_sequence_onehot(arr)
    rle = run_length_encode_states(states)

    letters: List[str] = []
    words: List[str] = []
    current_code: List[str] = []

    for st, l in rle:
        if st == "dot":
            # append a single '.' for a contiguous run of dot tokens
            current_code.append(".")
        elif st == "dash":
            # append a single '-' for a contiguous run of dash tokens
            current_code.append("-")
        elif st == "gap":
            # split letters/words purely by token-count gaps
            if l >= 3:
                if current_code:
                    code_str = "".join(current_code)
                    letters.append(CODE_TO_LETTER.get(code_str, "?"))
                    current_code = []
                if letters:
                    words.append("".join(letters))
                    letters = []
            elif l >= 1:
                if current_code:
                    code_str = "".join(current_code)
                    letters.append(CODE_TO_LETTER.get(code_str, "?"))
                    current_code = []
        else:
            # unknown -> ignore
            pass

    if current_code:
        code_str = "".join(current_code)
        letters.append(CODE_TO_LETTER.get(code_str, "?"))
    if letters:
        words.append("".join(letters))

    text = " ".join(words).strip()

    info = {
        "n_timesteps": float(arr.shape[0]),
        "n_rle_segments": float(len(rle)),
    }
    if debug:
        print("==== Decode Report (TOKENS) ====")
        print(f"Timesteps: {arr.shape[0]} | RLE segments: {len(rle)}")
        print(f"Decoded text: {text}")
    return text, info

# ==========================
# Main
# ==========================
def main():
    parser = argparse.ArgumentParser(description="Morse decoder from (dot,dash) 0/1 time series.")
    parser.add_argument("--input", type=str, required=True, help="CSV path (e.g. TE.csv, columns: dot,dash)")
    parser.add_argument("--gap-eps", type=float, default=0.5, help="Gap threshold tolerance in T units (default: 0.5)")
    parser.add_argument("--mode", type=str, choices=["auto", "onehot", "tokens"], default="auto",
                        help="Decoding mode: 'auto' (classify dot/dash by beep lengths), 'onehot' (use columns), or 'tokens' (treat each row as a discrete dot/dash token; any gap>=1 splits letters). Default: auto")
    parser.add_argument("--min-beep-len", type=int, default=1, help="Ignore beep segments shorter than this length (default: 1)")
    parser.add_argument("--prefix-greedy", action="store_true", help="Enable prefix-aware greedy segmentation when gaps are unreliable")
    args = parser.parse_args()

    arr = load_te_csv(args.input)
    if args.mode == "auto":
        text, info = decode_auto(arr, gap_eps=args.gap_eps, min_beep_len=args.min_beep_len, prefix_greedy=args.prefix_greedy, debug=True)
    elif args.mode == "onehot":
        text, info = decode_onehot(arr, gap_eps=args.gap_eps, debug=True)
    else:
        text, info = decode_tokens(arr, debug=True)

    # Print final line for easy parsing
    print("DECODED:", text)


if __name__ == "__main__":
    main()
