"""Six-target, visit-level multi-label prompts for COde MedGemma experiments."""

from pathlib import Path

from PIL import Image

CLASSES = ("Class III Malocclusion", "Dental Caries", "Gingivitis", "Pulpitis",
           "Tooth Loss", "Tooth Structure Loss")
NONE = "None of the six"
QUESTION = ("Based only on these dental images, identify which of the following conditions "
            "are present: " + ", ".join(CLASSES) + ". Reply with the condition names "
            "in that order, separated by semicolons; reply '" + NONE + "' if none apply. "
            "Do not add explanations.")


def answer(labels):
    if not isinstance(labels, list) or len(set(labels)) != len(labels) or any(x not in CLASSES for x in labels):
        raise ValueError("Invalid canonical label set")
    return "; ".join(x for x in CLASSES if x in labels) if labels else NONE


def parse(text):
    value = text.strip().strip(". \n\t")
    if value.casefold() == NONE.casefold():
        return []
    parts = [part.strip() for part in value.split(";")]
    mapping = {x.casefold(): x for x in CLASSES}
    if not parts or any(x.casefold() not in mapping for x in parts):
        return None
    mapped = [mapping[x.casefold()] for x in parts]
    return sorted(set(mapped), key=CLASSES.index) if len(mapped) == len(set(mapped)) else None


def messages(row, image_root: Path, include_answer=False):
    root = image_root.resolve(strict=True)
    parts = []
    for relative in row["images"]:
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Missing image or path outside image root")
        with Image.open(path) as image:
            parts.append({"type": "image", "image": image.convert("RGB").copy()})
    if not parts:
        raise ValueError("A visit needs at least one image")
    parts.append({"type": "text", "text": QUESTION})
    result = [{"role": "user", "content": parts}]
    if include_answer:
        result.append({"role": "assistant", "content": [{"type": "text", "text": answer(row["labels"])}]})
    return result


def encode(processor, row, image_root, max_tokens):
    import torch

    prompt = messages(row, image_root)
    full = prompt + [{"role": "assistant", "content": [{"type": "text", "text": answer(row["labels"])}]}]
    prefix = processor.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    inputs = processor.apply_chat_template(full, add_generation_prompt=False, tokenize=True,
                                           return_dict=True, return_tensors="pt")
    n, length = prefix["input_ids"].shape[-1], inputs["input_ids"].shape[-1]
    if length > max_tokens or not torch.equal(inputs["input_ids"][0, :n], prefix["input_ids"][0]):
        raise ValueError("Token limit exceeded or prompt prefix mismatch")
    labels = inputs["input_ids"].clone()
    labels[:, :n] = -100
    if "attention_mask" in inputs:
        labels[inputs["attention_mask"] == 0] = -100
    if not (labels != -100).any():
        raise ValueError("No assistant tokens")
    inputs["labels"] = labels
    return dict(inputs)


class Collator:
    def __init__(self, processor, image_root, max_tokens):
        self.processor, self.image_root, self.max_tokens = processor, image_root, max_tokens

    def __call__(self, rows):
        if len(rows) != 1:
            raise ValueError("Use batch size one for variable image counts")
        return encode(self.processor, rows[0], self.image_root, self.max_tokens)
