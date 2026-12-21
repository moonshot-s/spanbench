"""Compare local copies of the published tokenizer data. No model code is loaded."""

import hashlib
import json
from pathlib import Path
import sys

REPOS = {
    "dream": ("Dream-org/Dream-Coder-v0-Base-7B", "2346ccd3be517d0d314152b988a3b9bafa7d6d63"),
    "qwen": ("Qwen/Qwen2.5-Coder-7B", "0396a76181e127dfc13e5c5ec48a8cee09938b02"),
}
FILES = ("vocab.json", "merges.txt", "tokenizer_config.json")


def check(root):
    result = {}
    for label, (model, commit) in REPOS.items():
        data = root / label
        files = {name: (data / name).read_bytes() for name in FILES}
        print(f"{label}  https://huggingface.co/{model}/tree/{commit}")
        for name, content in files.items():
            print(f"  {hashlib.sha256(content).hexdigest()}  {name}")
        merges = files["merges.txt"].decode("utf-8").splitlines()
        if merges[0].startswith("#version:"):
            merges = merges[1:]
        config = json.loads(files["tokenizer_config.json"])
        tokens = {int(i): v["content"] for i, v in config["added_tokens_decoder"].items()}
        result[label] = json.loads(files["vocab.json"]), merges, tokens
    vocab, rules, dream = result["dream"]
    other_vocab, other_rules, qwen = result["qwen"]
    if vocab != other_vocab or rules != other_rules:
        raise ValueError("Base vocabulary or ordered merge rules differ")
    extra = {i: tok for i, tok in dream.items() if i not in qwen}
    if not qwen.items() <= dream.items() or extra != {
        151665: "<|beginoftext|>",
        151666: "<|mask|>",
    }:
        raise ValueError("Unexpected added token mapping")
    print(f"\nIdentical token-to-ID mappings for {len(vocab):,} base vocabulary entries.")
    print(
        f"Identical order for {len(rules):,} byte-pair merges after ignoring the version header."
    )
    print("Extra Dream-Coder tokens:", extra)


if __name__ == "__main__":
    check(Path(sys.argv[1]))
