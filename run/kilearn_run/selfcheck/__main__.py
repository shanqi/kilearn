"""`python -m kilearn_run.selfcheck --backend torch:cuda:0,1`: the device tier (kilearn_run.selfcheck)."""

from kilearn_run.selfcheck import main

__all__: list[str] = []

if __name__ == "__main__":
    raise SystemExit(main())
