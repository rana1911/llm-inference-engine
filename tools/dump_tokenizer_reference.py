#!/usr/bin/env python3
"""Write tokenizer test data, checked by two independent GPT-2 tokenizers.

    python tools/dump_tokenizer_reference.py models/gpt2

Reads vocab.json + merges.txt from the directory (the same files the C++ tokenizer
loads) and tokenizes 100 varied strings with BOTH
  1. Hugging Face's `tokenizers` library (the Rust tokenizer behind transformers), and
  2. a port of OpenAI's original gpt-2/src/encoder.py,
and stops if they disagree on a single id. Then writes tokenizer_reference.json:

    {
      "vocab_size": 50257, "num_merges": 50000,
      "token_bytes_hex": ["21", "22", ...],      # bytes of every token, as hex
      "cases": [ {"text": "Hello, my name is", "pieces": ["Hello", ",", " my", " name", " is"],
                  "ids": [15496, 11, 616, 1438, 318]}, ... ],
      "fuzz_cases": [ ...300 random strings of tricky characters, same format... ]
    }

Day 10 checks decode(ids) == text; Day 11 checks encode(text) == ids.

Note: "<|endoftext|>" inside text is treated as plain text (split into '<', '|', ...),
as in OpenAI's original tokenizer. Hugging Face's hub tokenizer instead turns it into
the special id 50256; the C++ engine adds that id itself, so plain text is what we test.
(Also: in transformers 5, GPT2Tokenizer(vocab_file=..., merges_file=...) silently
loads an EMPTY vocabulary, which is why the tokenizers library is used directly.)
"""

import json
import random
import sys
from functools import lru_cache
from pathlib import Path

import regex
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

HAND_WRITTEN = [
    "Hello, my name is",
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "I'm here, you're there, they've gone, we'll see, it's fine, he'd go, I'd've",
    "DON'T SHOUT; don't whisper.",
    "1234567890",
    "3.14159 and 2,718 and -42 and 1e-5",
    "Version 2.0.1 released on 2026-12-16 at 14:35",
    "email@example.com https://github.com/rana1911?tab=repositories",
    "a  b   c    d",            # runs of spaces
    "   leading spaces",
    "trailing spaces   ",
    "line one\nline two\n\nline four",
    "tabs\tand\ttabs",
    "\r\nwindows line ending\r\n",
    "int main() { return 0; }",
    "for (int i = 0; i < n; ++i) x[i] += y[i];",
    "def f(x):\n    return x ** 2  # square",
    "<html><body class=\"x\">hi</body></html>",
    "SELECT * FROM users WHERE id = 7;",
    "!!! ??? ... --- *** ### $$$ %%%",
    "café naïve résumé façade",
    "Größe Straße Übermut",
    "日本語のテキスト",
    "中文分词测试",
    "नमस्ते दुनिया",
    "Привет, мир!",
    "مرحبا بالعالم",
    "emoji 😀🚀🔥 and a family 👨‍👩‍👧",
    "math: ∑ ∫ √ π ≤ ≥ ≠ ∞",
    "€100 £50 ¥1000 ₹500",
    "zero​width space and non breaking",
    "Mixed CASE wORDs AnD tExT",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "antidisestablishmentarianism",
    "supercalifragilisticexpialidocious",
    "GPT-2 was released by OpenAI in 2019.",
    "The model has 124,439,808 parameters.",
    "C++ templates, Rust traits, Go interfaces",
    "x=1;y=2;z=x+y",
    "''' \"\"\" `backticks` ```code```",
    "<|endoftext|>",
    "before<|endoftext|>after",
    " ",
    "\n",
    "a",
    "?",
    "'s",
    "'S",
    "Ġ is a character too",
]


def build_fuzz_cases(n=300, seed=1911):
    """Random strings made of the characters tokenizers most often get wrong."""
    pool = (list("abcXYZ019 ") + ["'", "'s", "'re", "'ll", "'S", "  ", "   ", "\n", "\n\n", "\t",
            "\r\n", " \n", "\u00a0", "\u3000", "\u2009", "\x0b", "\x0c", "\x1c", "\x85",
            "é", "ß", "Ω", "ж", "中", "語", "ह", "ि", "ك", "😀", "👨‍👩‍👧", "🇮🇳", "½", "²", "٣", "Ⅻ",
            "€", "∑", "—", "…", "«", "»", "\u200b", "\u0301", "!", "?", ".", ",", "-", "_", "(", ")",
            "<|endoftext|>", "Ġ", "Ċ", "do", "n't", "123", "4.5", "x=1"])
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        s = "".join(rng.choice(pool) for _ in range(rng.randint(1, 25)))
        if s not in out:
            out.append(s)
    return out


def build_cases():
    cases = list(HAND_WRITTEN)
    # Variations: the same words after a space, in upper case, and joined differently,
    # until there are 100 distinct strings.
    for s in HAND_WRITTEN:
        for v in (" " + s, s.upper(), s.replace(" ", "")):
            if len(cases) >= 100:
                return cases
            if v and v not in cases:
                cases.append(v)
    return cases


# ---- OpenAI's encoder.py, ported (MIT licence, github.com/openai/gpt-2) ------------------

def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class OpenAIEncoder:
    PAT = regex.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

    def __init__(self, vocab, merge_lines):
        self.encoder = vocab
        self.byte_encoder = bytes_to_unicode()
        self.ranks = {tuple(m.split()): i for i, m in enumerate(merge_lines)}

    @lru_cache(maxsize=None)
    def bpe(self, token):
        word = tuple(token)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            first, second = best
            new, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new.append(first + second)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
        return word

    def encode(self, text):
        ids = []
        for piece in regex.findall(self.PAT, text):
            mapped = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
            ids.extend(self.encoder[t] for t in self.bpe(mapped))
        return ids


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    d = Path(sys.argv[1])
    vocab_path, merges_path = d / "vocab.json", d / "merges.txt"
    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    merge_lines = [l for l in merges_path.read_text(encoding="utf-8").split("\n")
                   if l and not l.startswith("#version")]

    # 1. Hugging Face tokenizers, configured like GPT-2's tokenizer.json.
    hf = Tokenizer(models.BPE.from_file(str(vocab_path), str(merges_path)))
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf.decoder = decoders.ByteLevel()
    assert hf.get_vocab_size() == len(vocab), "Hugging Face loaded the wrong vocabulary size"

    # 2. OpenAI's original algorithm.
    oa = OpenAIEncoder(vocab, merge_lines)

    def make_case(text):
        ids = hf.encode(text).ids
        assert ids == oa.encode(text), f"tokenizers disagree on {text!r}:\n{ids}\n{oa.encode(text)}"
        assert hf.decode(ids) == text, f"round trip failed for {text!r}"
        # The regex split, from OpenAI's pattern, checked against Hugging Face's own
        # pre-tokenizer (compared by character offsets).
        pieces = regex.findall(OpenAIEncoder.PAT, text)
        hf_spans = [span for _, span in hf.pre_tokenizer.pre_tokenize_str(text)]
        spans, pos = [], 0
        for p in pieces:
            spans.append((pos, pos + len(p)))
            pos += len(p)
        assert spans == hf_spans, f"pre-tokenizers disagree on {text!r}"
        return {"text": text, "pieces": pieces, "ids": ids}

    cases = [make_case(t) for t in build_cases()]
    fuzz_cases = [make_case(t) for t in build_fuzz_cases()]

    byte_decoder = {c: b for b, c in bytes_to_unicode().items()}
    vocab_by_id = sorted(vocab.items(), key=lambda kv: kv[1])
    assert [i for _, i in vocab_by_id] == list(range(len(vocab_by_id))), "ids not 0..N-1"
    token_bytes = [bytes(byte_decoder[c] for c in t).hex() for t, _ in vocab_by_id]

    out = {
        "vocab_size": len(vocab_by_id),
        "num_merges": len(merge_lines),
        "token_bytes_hex": token_bytes,
        "cases": cases,
        "fuzz_cases": fuzz_cases,
    }
    path = d / "tokenizer_reference.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    total = cases + fuzz_cases
    print(f"{len(cases)} strings + {len(fuzz_cases)} fuzz strings, {sum(len(c['ids']) for c in total)} "
          f"tokens: Hugging Face and OpenAI's algorithm agree on every piece and id")
    print(f"vocab {out['vocab_size']}, merges {out['num_merges']} -> {path}")


if __name__ == "__main__":
    main()