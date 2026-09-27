"""Shared model and example encoding for one-image MedGemma experiments."""
from pathlib import Path

from .data import QUESTION

MODEL_ID = "google/medgemma-1.5-4b-it"


def messages(row, image_root: Path, with_answer=False):
    from PIL import Image

    # The context manager closes the file; copy retains the decoded image.
    with Image.open(image_root / row["image"]) as source:
        image = source.convert("RGB")
    parts = [{"type": "image", "image": image}, {"type": "text", "text": QUESTION}]
    chat = [{"role": "user", "content": parts}]
    if with_answer:
        chat.append({"role": "assistant", "content": [{"type": "text", "text": row["label"]}]})
    return chat


def encode_example(processor, row, image_root: Path, max_tokens: int):
    import torch

    prompt = messages(row, image_root)
    complete = prompt + [{"role": "assistant", "content": [{"type": "text", "text": row["label"]}]}]
    prefix = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    full = processor.apply_chat_template(complete, add_generation_prompt=False, tokenize=True,
                                         return_dict=True, return_tensors="pt")
    n = prefix["input_ids"].shape[-1]
    length = full["input_ids"].shape[-1]
    if length > max_tokens:
        raise ValueError(f"Example {row['record_id']} has {length} tokens > max {max_tokens}; increase limit")
    if not torch.equal(full["input_ids"][0, :n], prefix["input_ids"][0]):
        raise ValueError("Prompt tokens are not a prefix of complete tokens; processor template changed")
    labels = full["input_ids"].clone()
    labels[:, :n] = -100
    if "attention_mask" in full:
        labels[full["attention_mask"] == 0] = -100
    full["labels"] = labels
    if not (labels != -100).any():
        raise ValueError("No assistant tokens to train")
    # Trainer calls the model on one sample per batch; remove processor batch dim.
    return {key: value.squeeze(0) if isinstance(value, torch.Tensor) and value.ndim and value.shape[0] == 1 else value
            for key, value in full.items()}


class OneExampleCollator:
    def __init__(self, processor, image_root, max_tokens):
        self.processor = processor
        self.image_root = image_root
        self.max_tokens = max_tokens

    def __call__(self, rows):
        if len(rows) != 1:
            raise ValueError("This multimodal collator requires batch size 1")
        example = encode_example(self.processor, rows[0], self.image_root, self.max_tokens)
        import torch

        unexpected = [key for key, value in example.items() if not isinstance(value, torch.Tensor)]
        if unexpected:
            raise TypeError(f"Processor returned non-tensor model inputs: {unexpected}")
        return {key: value.unsqueeze(0) for key, value in example.items()}
