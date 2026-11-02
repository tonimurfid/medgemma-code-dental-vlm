"""Regression tests for the actual collator -> encoder -> supervised target path.

No model download/GPU. Uses real CPU torch when installed, otherwise a NumPy
stand-in for the few tensor operations under test (not a model compatibility test).
"""

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi"))
from visit_multilabel import CLASSES, Collator, answer

try:
    import torch
    tensor = lambda data: torch.tensor(data)
    tensor_module = torch
except ImportError:
    import numpy as np

    class Tensor(np.ndarray):
        def clone(self):
            return self.copy()

    tensor = lambda data: np.array(data).view(Tensor)
    tensor_module = types.SimpleNamespace(equal=np.array_equal)


class Processor:
    def __init__(self, force_set=False):
        self.tokenizer = self
        self.force_set = force_set

    def apply_chat_template(self, chat, **kwargs):
        prompt = chat[0]["content"][-1]["text"] + "\nAssistant:\n"
        text = prompt
        if chat[-1]["role"] == "assistant":
            text += "Gingivitis" if self.force_set else chat[-1]["content"][0]["text"]
        ids = [ord(c) for c in text]
        if chat[-1]["role"] == "assistant":
            ids.append(0)  # synthetic end-of-turn token
        return {"input_ids": tensor([ids]), "attention_mask": tensor([[1] * len(ids)])}

    def decode(self, ids, **kwargs):
        return "".join(chr(i) for i in ids if i > 0)


class SupervisionTest(unittest.TestCase):
    def test_encoded_targets_and_prompt_mask(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(sys.modules, {"torch": tensor_module}):
            root = Path(directory)
            Image.new("RGB", (8, 8)).save(root / "image.jpg")
            for labels in ([], [CLASSES[2]], [CLASSES[0], CLASSES[2]], list(CLASSES)):
                row = {"images": ["image.jpg"], "labels": labels}
                for fmt in ("set", "binary"):
                    processor = Processor()
                    encoded = Collator(processor, root, 4096, fmt)([row])
                    targets = encoded["labels"]
                    text = processor.decode(targets[targets != -100].tolist())
                    self.assertEqual(text, answer(labels, fmt))
                    self.assertEqual(int(targets[0, 0]), -100)
            with self.assertRaisesRegex(ValueError, "Encoded assistant target"):
                Collator(Processor(force_set=True), root, 4096, "binary")([row])


if __name__ == "__main__":
    unittest.main()
