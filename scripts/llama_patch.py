"""Write the exact source changes that qres/llama_eval.py makes to llama.cpp before building it, as a unified diff
against the pinned commit, so that the evaluated binary can be rebuilt without running our pipeline.

  python scripts/llama_patch.py <perplexity.cpp at the pinned commit>   writes third-party/llama.cpp-<commit>.diff

The two changes are the ones applied in qres.llama_eval.build_llama and patch_ear: the running mean KL divergence is
printed with eight decimals (so that per-window values can be recovered from the running means), and the
full-vocabulary EAR is accumulated next to the KL divergence.
"""
from __future__ import annotations

import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from qres.llama_eval import EAR_EDITS, LLAMA_COMMIT  # noqa: E402

# the substitution build_llama makes with sed
KL_PRINT = ('LOG("    %10.5lf ± %10.5lf", kl_div.first, kl_div.second);',
            'LOG("    %12.8lf ± %12.8lf", kl_div.first, kl_div.second);')


def patched(text: str) -> str:
    old, new = KL_PRINT
    if text.count(old) != 1:
        raise SystemExit("KL print statement not found exactly once; is this the pinned commit?")
    text = text.replace(old, new)
    for old, new in EAR_EDITS:
        if text.count(old) != 1:
            raise SystemExit(f"EAR anchor not found exactly once: {old[:60]!r}")
        text = text.replace(old, new)
    return text


def main():
    src = Path(sys.argv[1])
    a = src.read_text()
    b = patched(a)
    rel = "tools/perplexity/perplexity.cpp"
    diff = difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True),
                                fromfile=f"a/{rel}", tofile=f"b/{rel}")
    out = ROOT / "third-party" / f"llama.cpp-{LLAMA_COMMIT[:8]}.diff"
    out.parent.mkdir(exist_ok=True)
    out.write_text(f"# llama.cpp {LLAMA_COMMIT}: changes applied by qres/llama_eval.py before building\n"
                   + "".join(diff))
    print("wrote", out)


if __name__ == "__main__":
    main()
