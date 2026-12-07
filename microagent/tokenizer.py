"""From-scratch Byte-Level BPE tokenizer with single-digit splitting and agent control tokens."""

import json
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple


# Dedicated single-token agent control primitives (IDs 0..9)
SPECIAL_TOKENS: List[str] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|sys|>",
    "<|user|>",
    "<|think|>",
    "<|call|>",
    "<|end_call|>",
    "<|obs|>",
    "<|ans|>",
]

# Explicit domain markers for MicroAgent v6-Pro (IDs 10..15; Physics of LM Part 3.3 + MoE specialization)
DOMAIN_TOKENS: List[str] = [
    "<|dom:py|>",
    "<|dom:rs|>",
    "<|dom:cpp|>",
    "<|dom:sec|>",
    "<|dom:tool|>",
    "<|dom:2k|>",
]

V6_SPECIAL_TOKENS: List[str] = SPECIAL_TOKENS + DOMAIN_TOKENS

# Pre-tokenization pattern (canonical space-free splitting for PointerCopyHead parity):
# 1. Single digits [0-9] are ALWAYS split individually (never merged into multi-digit chunks)
# 2. Words/identifiers split WITHOUT gluing leading spaces, so `topaz` after `<|obs|>`,
#    `=`, `'`, or ` ` always maps to the EXACT same token IDs for zero-shot Pointer-Copy!
# 3. Punctuation/operators and whitespace kept cleanly separated
PRETOKEN_RE = re.compile(
    r"[0-9]|[A-Za-z_]+|[^\sA-Za-z0-9_]+|\s+"
)


# Pure English + Code printable ASCII-97 base alphabet (strips all 128 non-English UTF-8
# high bytes 0x80..0xFF and all 31 non-printable control bytes except \t and \n -> saves 159 dead slots!)
ASCII_BASE_BYTES: List[int] = [9, 10] + list(range(32, 127))

_ASCII_NORM_TABLE = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2010": "-",
        "\u2011": "-",
        "\u00a0": " ",
        "\r": "\n",
    }
)


def normalize_english_ascii(text: str) -> str:
    """Deterministically normalize typographic punctuation and strip all non-English/non-ASCII chars."""
    s = text.replace("\r\n", "\n").translate(_ASCII_NORM_TABLE)
    return "".join(ch for ch in s if ch in "\t\n" or (32 <= ord(ch) <= 126))


class ByteBPETokenizer:
    """Compact lossless Byte-Level or English-Only ASCII-97 BPE tokenizer built from scratch in pure Python."""

    def __init__(
        self,
        merges: Optional[List[Tuple[int, int]]] = None,
        special_tokens: Optional[List[str]] = None,
        ascii_only: bool = False,
    ):
        self.special_tokens: List[str] = list(special_tokens or SPECIAL_TOKENS)
        self.special_to_id: Dict[str, int] = {
            tok: i for i, tok in enumerate(self.special_tokens)
        }
        self.id_to_special: Dict[int, str] = {
            i: tok for i, tok in enumerate(self.special_tokens)
        }
        self.byte_offset: int = len(self.special_tokens)
        self.ascii_only: bool = bool(ascii_only)
        self.base_bytes: List[int] = list(ASCII_BASE_BYTES) if self.ascii_only else list(range(256))
        self.base_vocab_size: int = len(self.base_bytes)
        self.byte_to_tid: Dict[int, int] = {
            b: self.byte_offset + idx for idx, b in enumerate(self.base_bytes)
        }

        # Build regex matching any special token literally
        escaped = [re.escape(t) for t in self.special_tokens]
        self._special_re = re.compile("(" + "|".join(escaped) + ")")

        # Merge table: (id_a, id_b) -> merged_id, and rank for encoding priority
        self.merges: List[Tuple[int, int]] = []
        self.merge_map: Dict[Tuple[int, int], int] = {}
        self.merge_rank: Dict[Tuple[int, int], int] = {}

        # Vocabulary byte lookup: token_id -> bytes (for base & merged tokens)
        self.vocab_bytes: Dict[int, bytes] = {
            self.byte_offset + idx: bytes([b]) for idx, b in enumerate(self.base_bytes)
        }

        # Small LRU-style cache for frequent pre-token chunks during encode
        self._chunk_cache: Dict[bytes, Tuple[int, ...]] = {}

        if merges:
            self._load_merges(merges)

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + self.base_vocab_size + len(self.merges)

    @property
    def pad_id(self) -> int:
        return self.special_to_id["<|pad|>"]

    @property
    def bos_id(self) -> int:
        return self.special_to_id["<|bos|>"]

    @property
    def eos_id(self) -> int:
        return self.special_to_id["<|eos|>"]

    def token_id(self, special_token: str) -> int:
        return self.special_to_id[special_token]

    def _load_merges(self, merges: List[Tuple[int, int]]) -> None:
        self.merges = []
        self.merge_map = {}
        self.merge_rank = {}
        self.vocab_bytes = {
            self.byte_offset + idx: bytes([b]) for idx, b in enumerate(self.base_bytes)
        }
        next_id = self.byte_offset + self.base_vocab_size
        for rank, (a, b) in enumerate(merges):
            pair = (int(a), int(b))
            self.merges.append(pair)
            self.merge_map[pair] = next_id
            self.merge_rank[pair] = rank
            self.vocab_bytes[next_id] = self.vocab_bytes[pair[0]] + self.vocab_bytes[pair[1]]
            next_id += 1
        self._chunk_cache.clear()

    def train(self, texts: List[str], vocab_size: int = 1536, verbose: bool = True) -> None:
        """Train BPE merges using an incremental inverted-index word frequency table."""
        min_vocab = self.byte_offset + self.base_vocab_size
        if vocab_size < min_vocab:
            raise ValueError(f"vocab_size must be >= {min_vocab}, got {vocab_size}")
        num_merges = vocab_size - min_vocab

        # Count unique pre-tokenized chunks (excluding special tokens & single digits)
        chunk_counts: Counter[Tuple[int, ...]] = Counter()
        for text in texts:
            parts = self._special_re.split(text)
            for part in parts:
                if not part or part in self.special_to_id:
                    continue
                if self.ascii_only:
                    part = normalize_english_ascii(part)
                for piece in PRETOKEN_RE.findall(part):
                    raw = piece.encode("utf-8")
                    if len(raw) <= 1:
                        # Single-byte tokens (including all ASCII digits '0'-'9') never merge
                        continue
                    ids = tuple(self.byte_to_tid[b] for b in raw if b in self.byte_to_tid)
                    if len(ids) > 1:
                        chunk_counts[ids] += 1

        words: List[List[int]] = [list(w) for w in chunk_counts.keys()]
        freqs: List[int] = list(chunk_counts.values())

        # Initial pair frequencies & inverted index (pair -> set of word indices)
        pair_counts: Dict[Tuple[int, int], int] = defaultdict(int)
        pair_to_words: Dict[Tuple[int, int], set] = defaultdict(set)

        for idx, word in enumerate(words):
            f = freqs[idx]
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                pair_counts[p] += f
                pair_to_words[p].add(idx)

        learned_merges: List[Tuple[int, int]] = []
        next_id = self.byte_offset + self.base_vocab_size

        for step in range(num_merges):
            if not pair_counts:
                break
            # Pick most frequent pair (tie-break deterministically)
            best_pair = max(pair_counts.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))[0]
            if pair_counts[best_pair] < 2:
                break

            a, b = best_pair
            learned_merges.append(best_pair)
            affected = list(pair_to_words.pop(best_pair, ()))
            pair_counts.pop(best_pair, None)

            for w_idx in affected:
                word = words[w_idx]
                f = freqs[w_idx]
                if len(word) < 2:
                    continue

                # Subtract old pairs for this word
                for i in range(len(word) - 1):
                    p = (word[i], word[i + 1])
                    if p != best_pair:
                        pair_counts[p] -= f
                        if pair_counts[p] <= 0:
                            pair_counts.pop(p, None)
                        if p in pair_to_words:
                            pair_to_words[p].discard(w_idx)

                # Merge occurrences of (a, b) -> next_id
                new_word: List[int] = []
                i = 0
                n = len(word)
                while i < n:
                    if i < n - 1 and word[i] == a and word[i + 1] == b:
                        new_word.append(next_id)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                words[w_idx] = new_word

                # Add new pairs for updated word
                for i in range(len(new_word) - 1):
                    p = (new_word[i], new_word[i + 1])
                    pair_counts[p] += f
                    pair_to_words[p].add(w_idx)

            next_id += 1
            if verbose and ((step + 1) % 250 == 0 or step + 1 == num_merges):
                print(
                    f"[tokenizer] merge {step + 1}/{num_merges} | vocab={next_id}",
                    flush=True,
                )

        self._load_merges(learned_merges)

    def _encode_chunk(self, raw: bytes) -> Tuple[int, ...]:
        cached = self._chunk_cache.get(raw)
        if cached is not None:
            return cached

        ids = [self.byte_to_tid[b] for b in raw if b in self.byte_to_tid]
        if len(ids) <= 1 or not self.merge_rank:
            res = tuple(ids)
            if len(self._chunk_cache) < 32768:
                self._chunk_cache[raw] = res
            return res

        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(ids) - 1):
                p = (ids[i], ids[i + 1])
                r = self.merge_rank.get(p)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = p
            if best_pair is None:
                break
            merged_id = self.merge_map[best_pair]
            new_ids: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == best_pair[0] and ids[i + 1] == best_pair[1]:
                    new_ids.append(merged_id)
                    i += 2
                else:
                    new_ids.append(ids[i])
                    i += 1
            ids = new_ids

        res = tuple(ids)
        if len(self._chunk_cache) < 32768:
            self._chunk_cache[raw] = res
        return res

    def encode(self, text: str, allow_special: bool = True) -> List[int]:
        """Encode string to token IDs. Special tokens are matched when allow_special=True."""
        out: List[int] = []
        parts = self._special_re.split(text) if allow_special else [text]
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special_to_id:
                out.append(self.special_to_id[part])
                continue
            if self.ascii_only:
                part = normalize_english_ascii(part)
            for piece in PRETOKEN_RE.findall(part):
                raw = piece.encode("utf-8")
                if len(raw) == 1:
                    tid = self.byte_to_tid.get(raw[0])
                    if tid is not None:
                        out.append(tid)
                else:
                    out.extend(self._encode_chunk(raw))
        return out

    def decode(self, ids: List[int], skip_special: bool = False) -> str:
        """Decode token IDs back to a UTF-8 string."""
        chunks: List[str] = []
        byte_buf = bytearray()

        def flush_bytes() -> None:
            if byte_buf:
                chunks.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for tid in ids:
            if tid in self.id_to_special:
                flush_bytes()
                if not skip_special:
                    chunks.append(self.id_to_special[tid])
            else:
                b = self.vocab_bytes.get(tid)
                if b is not None:
                    byte_buf.extend(b)
        flush_bytes()
        return "".join(chunks)

    def decode_token_bytes(self, tid: int) -> bytes:
        """Return exact bytes for a non-special token ID (used by FSM prefix trie)."""
        return self.vocab_bytes.get(tid, b"")

    def build_engram_canon_map(self) -> List[int]:
        """Build deterministic canonical token-ID compression map for DeepSeek Engram N-gram hashing.

        Collapses ASCII case and repeated whitespace into canonical IDs (cutting N-gram cardinality ~20-25%)
        while keeping each special/domain token mapped to its own distinct ID.
        """
        canon_ids: List[int] = [0] * self.vocab_size
        norm_to_cid: Dict[bytes, int] = {}
        next_cid = self.byte_offset
        for tid in range(self.vocab_size):
            if tid < self.byte_offset:
                canon_ids[tid] = tid
                continue
            raw = self.vocab_bytes.get(tid, b"")
            # Lowercase ASCII & collapse consecutive whitespace bytes into single space
            norm_buf = bytearray()
            prev_ws = False
            for b in raw:
                if b in (9, 10, 13, 32):
                    if not prev_ws:
                        norm_buf.append(32)
                        prev_ws = True
                else:
                    if 65 <= b <= 90:
                        norm_buf.append(b + 32)
                    else:
                        norm_buf.append(b)
                    prev_ws = False
            key = bytes(norm_buf)
            cid = norm_to_cid.get(key)
            if cid is None:
                cid = next_cid
                norm_to_cid[key] = cid
                next_cid += 1
            canon_ids[tid] = cid
        return canon_ids

    def save(self, path: str) -> None:
        payload = {
            "special_tokens": self.special_tokens,
            "merges": [[a, b] for a, b in self.merges],
            "vocab_size": self.vocab_size,
            "ascii_only": self.ascii_only,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

    @classmethod
    def load(cls, path: str) -> "ByteBPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        merges = [(int(a), int(b)) for a, b in payload["merges"]]
        return cls(
            merges=merges,
            special_tokens=payload["special_tokens"],
            ascii_only=bool(payload.get("ascii_only", False)),
        )
