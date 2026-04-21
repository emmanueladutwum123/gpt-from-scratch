from typing import List


class CharTokenizer:
    """Character-level tokenizer — maps each unique character to an integer id."""

    def __init__(self, text: str):
        chars = sorted(set(text))
        self.vocab_size = len(chars)
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.itos = {i: c for c, i in self.stoi.items()}

    def encode(self, text: str) -> List[int]:
        return [self.stoi[c] for c in text]

    def decode(self, ids: List[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str) -> None:
        import json
        with open(path, "w") as f:
            json.dump({"stoi": self.stoi, "itos": {str(k): v for k, v in self.itos.items()}}, f)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        import json
        obj = cls.__new__(cls)
        with open(path) as f:
            d = json.load(f)
        obj.stoi = d["stoi"]
        obj.itos = {int(k): v for k, v in d["itos"].items()}
        obj.vocab_size = len(obj.stoi)
        return obj
