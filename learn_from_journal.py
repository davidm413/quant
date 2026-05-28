from __future__ import annotations

import argparse

from options_team import learn_from_journal


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a learning note from dry-run journal tickets.")
    parser.add_argument("--symbol", default=None)
    args = parser.parse_args()
    note = learn_from_journal(symbol=args.symbol)
    print(note.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
