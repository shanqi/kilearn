"""Model releases from the Hugging Face Hub, made into kilearn artifacts.

- `fetch`: a release downloaded at a pinned commit, every file's size and SHA-256 checked against the Hub's and
  written to `release-files.json` (`kiln.release-files/1`); `verify_release` re-hashes them later.
- `release`: a fetched release imported into a kilearn checkpoint artifact and its tokenizer folder, stored in fp32 (a
  base that trains) or bf16 (a frozen adapter base), with `release.json` (`kiln.release/1`) saying what was done.
- `templates`: a release's chat template edited, pinned to its hash, where its own trains an answer after another
  prompt than the one it serves (which kilearn's codec refuses).
- `admission`: a model admitted under a policy against kilearn's support records, the project's own folder first;
  `write_shrunk` for a CPU gate of a release too large to gate whole.

What a project chooses is passed in, never written here: its records folder and the name it is recorded under, and
its own onboarding declarations (`release.import_release(declarations=)`, `admission.admit(declarations=)`).
"""

__all__: list[str] = []
