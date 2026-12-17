import base64
from pathlib import Path

import tiktoken


class Tokenizer:
    pat_str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

    def __init__(self, model_path: str):
        with open(model_path, "rb") as f:
            mergeable_ranks = {
                base64.b64decode(token): int(rank)
                for token, rank in (line.split() for line in f.read().splitlines() if line)
            }
        num_base_tokens = len(mergeable_ranks)

        special_names = [
            "<|begin_of_text|>",
            "<|end_of_text|>",
            "<|reserved_special_token_0|>",
            "<|reserved_special_token_1|>",
            "<|finetune_right_pad_id|>",
            "<|reserved_special_token_2|>",
            "<|start_header_id|>",
            "<|end_header_id|>",
            "<|eom_id|>",
            "<|eot_id|>",
            "<|python_tag|>",
        ] + [f"<|reserved_special_token_{i}|>" for i in range(3, 256 - 8)]
        self.special_tokens = {name: num_base_tokens + i for i, name in enumerate(special_names)}

        self.model = tiktoken.Encoding(
            name=Path(model_path).name,
            pat_str=self.pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )

        self.n_words = num_base_tokens + len(special_names)
        self.bos_id = self.special_tokens["<|begin_of_text|>"]
        self.eos_id = self.special_tokens["<|end_of_text|>"]
        self.eot_id = self.special_tokens["<|eot_id|>"]         # End of Turn
        self.pad_id = -1
        self.stop_tokens = {self.eos_id, self.eot_id}

    def encode(self, s: str, bos: bool = True, eos: bool = False) -> list[int]:
        tokens = self.model.encode(s, allowed_special=set(), disallowed_special=())
        if bos:
            tokens = [self.bos_id] + tokens
        if eos:
            tokens = tokens + [self.eos_id]
        return tokens

    def decode(self, tokens: list[int]) -> str:
        return self.model.decode(tokens)
