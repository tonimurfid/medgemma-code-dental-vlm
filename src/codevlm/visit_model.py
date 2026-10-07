"""Visit-level multi-image encoding for MedGemma; one visit per model batch."""

from pathlib import Path


CLASSES = ("Class III Malocclusion", "Dental Caries", "Gingivitis", "Pulpitis",
           "Tooth Loss", "Tooth Structure Loss")
QUESTION = "Based only on these dental images, choose exactly one diagnosis from: " + ", ".join(CLASSES) + ". Reply with only the diagnosis name."


def chat_for_visit(row, image_root: Path, include_answer=False):
    from PIL import Image

    root = image_root.resolve(strict=True)
    parts = []
    for relative in row["images"]:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Image missing or outside extracted dataset")
        with Image.open(path) as source:
            parts.append({"type": "image", "image": source.convert("RGB").copy()})
    if not parts:
        raise ValueError("Visit has no images")
    parts.append({"type": "text", "text": QUESTION})
    messages = [{"role": "user", "content": parts}]
    if include_answer:
        if row["label"] not in CLASSES:
            raise ValueError("Unknown canonical diagnosis")
        messages.append({"role": "assistant", "content": [{"type": "text", "text": row["label"]}]})
    return messages


def encode_visit(processor, row, image_root: Path, max_tokens: int):
    import torch

    prompt = chat_for_visit(row, image_root)
    full_messages = prompt + [{"role": "assistant", "content": [{"type": "text", "text": row["label"]}]}]
    prefix = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    complete = processor.apply_chat_template(full_messages, add_generation_prompt=False, tokenize=True,
                                             return_dict=True, return_tensors="pt")
    n = prefix["input_ids"].shape[-1]
    length = complete["input_ids"].shape[-1]
    if length > max_tokens:
        raise ValueError(f"Visit exceeds max token length ({length} > {max_tokens})")
    if not torch.equal(complete["input_ids"][0, :n], prefix["input_ids"][0]):
        raise ValueError("Prompt tokens are not a prefix of the labeled conversation")
    labels = complete["input_ids"].clone()
    labels[:, :n] = -100
    if "attention_mask" in complete:
        labels[complete["attention_mask"] == 0] = -100
    if not (labels != -100).any():
        raise ValueError("No assistant tokens to train")
    complete["labels"] = labels
    if any(not isinstance(value, torch.Tensor) for value in complete.values()):
        raise TypeError("Processor returned a non-tensor model input")
    # The processor already supplies the correct batch and flattened image dimensions.
    return dict(complete)


class VisitCollator:
    def __init__(self, processor, image_root, max_tokens):
        self.processor = processor
        self.image_root = image_root
        self.max_tokens = max_tokens

    def __call__(self, examples):
        if len(examples) != 1:
            raise ValueError("Visit collator requires per-device batch size 1")
        return encode_visit(self.processor, examples[0], self.image_root, self.max_tokens)
