# The public API

kilearn, kilearn-cloud and kilearn-run each say what they export: **a name is public when its module lists it in `__all__`.**
Anything else is private and may change in any commit, even when it has no leading underscore and even when another
project imports it today: the names a module imports, its helpers, its constants, and every underscore name.

Every module of the three packages has an `__all__`, apart from `kilearn.examples`, which is left out on purpose:
example programs to read and run (`python -m kilearn.examples.adapters.lora_sft`), not an API.

A package with no names of its own (`kilearn`, `kilearn.cli`, `kilearn_run.data`, ...) exports nothing: its submodules are
the API. A command-line module (`kilearn.cli.*`) exports `main`; its interface is the command line, `--help`.

## What is exported

A module exports what is meant to be used from outside it:

- what a downstream project, kilearn-run, kilearn-cloud or kilearn's examples use of it;
- what the READMEs and the module docstrings name as its interface;
- the exceptions its exported functions raise, so a caller can catch them by name.

Each module's docstring says what its names do. [`public-api.txt`](public-api.txt) lists every
exported name with its signature: a function's parameters, defaults and annotations, a class's constructor and the
public methods and properties it defines (a Protocol's attributes too, with their annotations), a constant's type (and
its value when it is a short string, number or tuple of them).

## How the API changes

The API changes only through a reviewed change to `docs/public-api.txt`:

```bash
.venv/bin/python tools/public_api.py           # compare the installed packages with the file; prints the diff
make api                                       # or: tools/public_api.py --write, to regenerate it
```

`tools/tests/test_public_api.py` fails when the installed packages differ from the file: a name added to or taken
out of an `__all__`, a parameter renamed, added or given another default, an annotation changed, a method added to an
exported class. A pull request that means the change commits the regenerated file with it, so the diff of that file
is what a reviewer reads. A change to a private name touches nothing here.

kilearn is a research prototype at version 0.0.1: its public API can still change, but never silently.

## Types

Each package ships `py.typed` (PEP 561), so a type checker reads the annotations in the installed packages.
`tools/verify_installation.py --require-wheels` checks that every built wheel carries it.
