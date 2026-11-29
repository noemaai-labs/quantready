"""Which WikiText-2 article each llama-perplexity window scores, for document-level bootstrap intervals.

llama_eval writes WikiText-2 test as "".join(rows) and llama-perplexity tokenizes it whole, cuts it into chunks of
--ctx tokens, and scores the second half of each chunk. Articles start at lines of the form " = Title = ". Each window
is assigned to the article that holds the majority of its scored tokens.

Usage: python scripts/wiki_docs.py <wikitext test parquet> <tokenizer.json> <out.json> [--name qwen3]
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter

import pyarrow.parquet as pq
from tokenizers import Tokenizer


def main(parquet: str, tok_path: str, out: str, name: str = "qwen3"):
    rows = pq.read_table(parquet).column("text").to_pylist()
    text = "".join(rows)
    starts, pos = [], 0
    for r in rows:
        if re.fullmatch(r" = [^=].* = \n", r):
            starts.append(pos)
        pos += len(r)
    tok = Tokenizer.from_file(tok_path)
    enc = tok.encode(text, add_special_tokens=False)
    tok_art = []
    j = -1
    for (s, _) in enc.offsets:
        while j + 1 < len(starts) and starts[j + 1] <= s:
            j += 1
        tok_art.append(max(j, 0))
    res = {"tokenizer": name, "n_tokens": len(enc.ids), "n_articles": len(starts), "windows": {}}
    for ctx in (512, 2048):
        n = len(enc.ids) // ctx
        arts = []
        for i in range(n):
            scored = tok_art[i * ctx + ctx // 2: (i + 1) * ctx]
            arts.append(Counter(scored).most_common(1)[0][0])
        res["windows"][str(ctx)] = arts
        first = {k: len(set(arts[:k])) for k in (40, 100)}
        print(f"ctx {ctx}: {n} windows; articles among the first 40 / 100 windows: {first}")
    with open(out, "w") as f:
        json.dump(res, f)
    print(res["n_tokens"], "tokens,", res["n_articles"], "articles")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], *(a[4:5] if "--name" in a else []))
