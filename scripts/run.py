import argparse
from importlib import import_module
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

COMMANDS = {
    "retrieval": "scripts.retrieval",
    "reconstruction": "scripts.reconstruction",
    "score": "eval.reconstruction",
    "score-online": "eval.online",
    "train": "training.run",
    "prepare": "data.prepare",
    "validate": "scripts.validate",
    "compare": "scripts.compare",
}


def main():
    parser = argparse.ArgumentParser(description="UniMind training and evaluation")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(sys.argv[1:2])
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    import_module("unified_model." + COMMANDS[args.command]).main()


if __name__ == "__main__":
    main()
