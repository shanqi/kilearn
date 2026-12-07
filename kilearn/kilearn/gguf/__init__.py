"""GGUF files: reading llama.cpp's format and importing what it holds as kilearn models.

`kilearn.gguf.ternary` imports a published ternary model (llama.cpp's Qwen3.5 layout, Hadamard-folded) onto a two-bit
contract; its reader (`ternary.File`) is the package's GGUF reader until other importers need one of their own.
"""

__all__: list[str] = []
