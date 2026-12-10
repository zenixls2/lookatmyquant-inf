"""Tokenizer-only boundary between the upstream chat API and a token-ID runtime."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


class TokenizerAdapter:
    """Reuse the upstream server's request formatting without constructing its model."""

    def __init__(self, tokenizer, server, *, reasoning_effort="medium",
                 no_repeat_guard=False):
        self.tokenizer = tokenizer
        self.server = server
        self._engine = server.Engine.__new__(server.Engine)
        self._engine.tok = tokenizer
        self._engine.args = SimpleNamespace(
            reasoning_effort=reasoning_effort,
            no_repeat_guard=no_repeat_guard,
        )
        hf = getattr(tokenizer, "_tokenizer", tokenizer)
        vocab = hf.get_vocab()
        self.special_ids = {}
        for name, marker in server.SPECIAL.items():
            token_id = vocab.get(marker)
            if type(token_id) is not int or token_id < 0:
                raise ValueError(f"tokenizer has no {marker}")
            self.special_ids[name] = token_id

    @classmethod
    def load(cls, directory, upstream, **kwargs):
        """Load local tokenizer assets only; no upstream Runtime or Engine initializer."""
        directory = Path(directory).resolve(strict=True)
        if not directory.is_dir() or not (directory / "tokenizer.json").is_file():
            raise ValueError("expected a local Inkling tokenizer directory")
        server_path = Path(upstream).resolve(strict=True) / "runtime_mlx/server.py"
        spec = importlib.util.spec_from_file_location("_kv_tokenizer_server", server_path)
        server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(server)

        # The tokenizer utility itself uses HF/tokenizers on CPU. Avoid the
        # upstream model loader, including configuration-dependent model imports.
        from mlx_lm.tokenizer_utils import load
        tokenizer = load(directory, {"local_files_only": True, "trust_remote_code": False})
        return cls(tokenizer, server, **kwargs)

    def render(self, request):
        """Upstream /v1/render semantics (no repetition guard)."""
        return self._engine.render(request)

    def tokenize(self, content, add_special=False):
        """Upstream /v1/tokenize semantics."""
        if not isinstance(content, str) or type(add_special) is not bool:
            raise self.server.RequestError(
                400, "tokenize requires string content and boolean add_special")
        return list(self._engine.tokenize(content, add_special))

    def prepare_prompt(self, request):
        """Return generation prompt IDs and metadata before runtime admission."""
        encoded, effort, tool_names = self._engine._apply_template(
            dict(request, add_generation_prompt=True), tokenize=True, guard=True)
        if isinstance(encoded, dict):
            encoded = encoded["input_ids"]
        elif hasattr(encoded, "input_ids"):
            encoded = encoded.input_ids
        ids = [int(token) for token in encoded]
        if not ids:
            raise self.server.RequestError(400, "chat template produced no tokens")
        return {"ids": ids, "effort": effort, "tool_names": sorted(tool_names)}

    def decode(self, ids):
        """Keep structural markers and whitespace, as the upstream parser does."""
        return self.tokenizer.decode(
            ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def output_parser(self, tool_names=()):
        """Create request-local upstream parser for generated token IDs."""
        return self.server.OutputParser(self.tokenizer, self.special_ids, tool_names)
