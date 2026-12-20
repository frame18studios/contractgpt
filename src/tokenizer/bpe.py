"""Byte-level BPE tokenizer, implemented from scratch.

No third-party tokenizer: training learns merge rules from the corpus and
encoding applies them in rank order, with a cache for repeated words.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PRETOKEN_RE = re.compile(r"\w+|[^\w\s]|\s+")
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>")


def _merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    """Byte-level BPE: every input is encodable, nothing is ever <unk>."""

    def __init__(self, merges: dict[tuple[int, int], int] | None = None):
        self.merges: dict[tuple[int, int], int] = merges or {}
        self.specials: dict[str, int] = {
            tok: 256 + len(self.merges) + i for i, tok in enumerate(SPECIAL_TOKENS)
        }
        self._cache: dict[bytes, list[int]] = {}
        self._reverse: dict[int, tuple[int, int]] = {new: pair for pair, new in self.merges.items()}
        self._byte_cache: dict[int, bytes] = {}

    # ------------------------------------------------------------------ size
    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.specials)

    @property
    def pad_id(self) -> int:
        return self.specials["<pad>"]

    @property
    def bos_id(self) -> int:
        return self.specials["<bos>"]

    @property
    def eos_id(self) -> int:
        return self.specials["<eos>"]

    # --------------------------------------------------------------- training
    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 8192, min_frequency: int = 2) -> "BPETokenizer":
        """Learn merges over the corpus until vocab_size tokens exist."""
        word_counts: Counter[bytes] = Counter()
        for text in texts:
            for pretoken in PRETOKEN_RE.findall(text):
                word_counts[pretoken.encode("utf-8")] += 1

        words: dict[tuple[int, ...], int] = {
            tuple(word): count for word, count in word_counts.items()
        }
        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[tuple[int, ...]]] = defaultdict(set)
        for word, count in words.items():
            for pair in zip(word, word[1:]):
                pair_counts[pair] += count
                pair_words[pair].add(word)

        merges: dict[tuple[int, int], int] = {}
        n_target = vocab_size - len(SPECIAL_TOKENS)
        for new_id in range(256, n_target):
            if not pair_counts:
                break
            pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[pair] < min_frequency:
                break
            merges[pair] = new_id

            for word in list(pair_words[pair]):
                count = words[word]
                for p in zip(word, word[1:]):
                    pair_counts[p] -= count
                    pair_words[p].discard(word)
                merged = tuple(_merge(list(word), pair, new_id))
                del words[word]
                words[merged] = words.get(merged, 0) + count
                for p in zip(merged, merged[1:]):
                    pair_counts[p] += count
                    pair_words[p].add(merged)

        return cls(merges)

    # ---------------------------------------------------------------- encoding
    def _encode_pretoken(self, pretoken: bytes) -> list[int]:
        cached = self._cache.get(pretoken)
        if cached is not None:
            return cached
        ids = list(pretoken)
        while len(ids) >= 2:
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        self._cache[pretoken] = ids
        return ids

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        for pretoken in PRETOKEN_RE.findall(text):
            ids.extend(self._encode_pretoken(pretoken.encode("utf-8")))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_batch(self, texts: list[str], max_length: int | None = None) -> list[list[int]]:
        encoded = [self.encode(t) for t in texts]
        if max_length:
            encoded = [ids[:max_length] for ids in encoded]
        return encoded

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Encode and return each token's [start, end) character range in text."""
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        for match in PRETOKEN_RE.finditer(text):
            pretoken = match.group(0)
            base = match.start()
            consumed = b""
            for token in self._encode_pretoken(pretoken.encode("utf-8")):
                piece = self._token_bytes(token)
                consumed += piece
                end = base + len(consumed.decode("utf-8", errors="ignore"))
                start = end - len(piece.decode("utf-8", errors="ignore"))
                ids.append(token)
                offsets.append((start, end))
        return ids, offsets

    # ---------------------------------------------------------------- decoding
    def _token_bytes(self, token: int) -> bytes:
        cached = self._byte_cache.get(token)
        if cached is not None:
            return cached
        stack = [token]
        seq: list[int] = []
        while stack:
            cur = stack.pop()
            if cur in self._reverse:
                stack.append(self._reverse[cur][1])
                stack.append(self._reverse[cur][0])
            else:
                seq.append(cur)
        out = bytes(seq)
        self._byte_cache[token] = out
        return out

    def decode(self, ids: list[int]) -> str:
        special_ids = set(self.specials.values())
        return (
            b"".join(self._token_bytes(t) for t in ids if t not in special_ids)
            .decode("utf-8", errors="replace")
        )

    # -------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"merges": [[a, b, new] for (a, b), new in self.merges.items()]}
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = {(a, b): new for a, b, new in payload["merges"]}
        return cls(merges)
