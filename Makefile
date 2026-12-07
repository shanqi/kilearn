PYTHON ?= $(CURDIR)/.venv/bin/python
PYTEST_ARGS ?=

.PHONY: test test-isolated records mutation wheels api

test:
	$(PYTHON) -m pytest -q $(PYTEST_ARGS)

test-isolated:
	$(PYTHON) tools/verify_installation.py

# The onboarding gate re-run for every committed support record; `make test` re-runs T0's five (kilearn/tests/test_onboard.py).
records:
	KILEARN_ALL_RECORDS=1 $(PYTHON) -m pytest -q kilearn/tests/test_onboard.py -k test_the_committed_record_is_what_the_gate_produces_now $(PYTEST_ARGS)

mutation:
	$(PYTHON) tools/mutation_check.py --root kilearn

wheels:
	$(PYTHON) -m pip wheel --no-deps --wheel-dir dist ./kilearn ./cloud ./run

# The public API's snapshot (docs/public-api.txt), regenerated from the installed packages; commit it with the change.
api:
	$(PYTHON) tools/public_api.py --write
