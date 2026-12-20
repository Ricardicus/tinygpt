"""Create a tokenizer for fresh pretraining with one extra end-of-document ID."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bpe import BPE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tokenizer = BPE()
    tokenizer.load(args.source)
    tokenizer.add_eod()
    with args.output.open("x", encoding="utf-8") as output:
        tokenizer.write_json(output)
    print(f"Saved {args.output} with vocabulary size {tokenizer.vocab_size} and EOD ID {tokenizer.eod_id}")


if __name__ == "__main__":
    main()
