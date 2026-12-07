"""Command line of the SFT stage on a two-bit student: `python -m kilearn.cli.w2_sft train ...` (kilearn/w2/sft.py has the
stage, its options and its chat-rows reader).
"""

from kilearn.w2.sft import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
