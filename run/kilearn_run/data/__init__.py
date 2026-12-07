"""Data: compiled sets and the streams that read them (run/README.md, "Data").

- `compiled`: a compiled set, token shards per split with a content-addressed manifest (`kiln.dataset/1`), and the
  aliases older sets are read under.
- `chat`, `pairs`, `soft`: the compilers, conversations to a set, pairs of replies to a pair set, a teacher's
  probabilities to a soft set.
- `stream`: batches from one split in a seeded order, resumable, with length grouping and a positions budget.
- `checks`: what a project checks on a set as a stream reads it.
"""

__all__: list[str] = []
