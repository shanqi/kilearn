"""Command line of the on-policy stages of a two-bit run: `python -m kilearn.cli.w2_policy opd ...` and `... rl ...`
(kilearn/w2/policy.py has the stages, their options, the sampler and the rollout step files).
"""

from kilearn.w2.policy import main

__all__ = ["main"]

if __name__ == "__main__":
    raise SystemExit(main())
