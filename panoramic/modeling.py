"""Model/processor loading, LoRA targets and example encoding for MedGemma 1.5 and 2."""

import re

from panoramic import prompting
from panoramic.data import load_images

MODELS = {
    "medgemma15": "google/medgemma-1.5-4b-it",
    "medgemma2": "google/medgemma-2-E4B-it",
}
LANGUAGE_LORA = r".*language_model\.layers\.\d+\.(self_attn|mlp)\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
# Gemma 4 wraps vision projections in Gemma4ClippableLinear(.linear); Gemma 3 SigLIP uses q/k/v/out_proj, fc1/fc2.
VISION_LORA = r".*vision_tower\.(encoder\.layers|vision_model\.encoder\.layers)\.\d+\..*(q_proj|k_proj|v_proj|o_proj|out_proj|fc1|fc2|gate_proj|up_proj|down_proj)(\.linear)?"


def resolve_model(name):
    return MODELS.get(name, name)


def load_processor(model_id, image_tokens=None):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id)
    if image_tokens is not None:
        image_processor = getattr(processor, "image_processor", None)
        if not hasattr(image_processor, "max_soft_tokens"):
            raise ValueError(f"{model_id}: processor has no adjustable visual token budget")
        image_processor.max_soft_tokens = image_tokens
    return processor


def shrink_config(config):
    """Same architecture/tokenizer as ``config`` but tiny, for CPU pipeline tests only."""
    text = config.text_config
    text.num_hidden_layers = 2
    text.hidden_size = 64
    text.intermediate_size = 128
    text.num_attention_heads = 2
    text.num_key_value_heads = 1
    text.head_dim = 32
    if getattr(text, "layer_types", None):
        text.layer_types = ["sliding_attention", "full_attention"]
    for attribute, value in (("hidden_size_per_layer_input", 16), ("num_kv_shared_layers", 0),
                             ("per_layer_config", {}), ("global_head_dim", 32),
                             ("enable_moe_block", False)):
        if hasattr(text, attribute):
            setattr(text, attribute, value)
    if hasattr(text, "intermediate_size") and isinstance(getattr(text, "intermediate_size"), list):
        text.intermediate_size = [128, 128]
    vision = config.vision_config
    vision.num_hidden_layers = 1
    vision.hidden_size = 32
    vision.intermediate_size = 64
    vision.num_attention_heads = 2
    if hasattr(vision, "num_key_value_heads"):
        vision.num_key_value_heads = 2
    if hasattr(vision, "head_dim"):
        vision.head_dim = 16
    if getattr(config, "audio_config", None) is not None:
        config.audio_config = None
    return config


def lora_targets(model, include_vision=False):
    pattern = re.compile(LANGUAGE_LORA + ("|" + VISION_LORA if include_vision else ""))
    import torch

    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and pattern.fullmatch(n)]
    if not any("language_model" in n for n in names):
        raise RuntimeError("No language-model LoRA targets found; the architecture changed")
    if include_vision and not any("vision_tower" in n for n in names):
        raise RuntimeError("No vision-tower LoRA targets found")
    return names


def load_model(model_id, mode, dtype=None):
    """mode: 'qlora' (4-bit NF4, CUDA), 'bf16' (full precision eval) or 'tiny' (random tiny CPU model)."""
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText

    if mode == "tiny":
        config = shrink_config(AutoConfig.from_pretrained(model_id))
        torch.manual_seed(0)
        return AutoModelForImageTextToText.from_config(config, dtype=torch.float32), torch.float32
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for real MedGemma weights; use --tiny-random for CPU tests")
    if dtype is None:
        if not torch.cuda.is_bf16_supported():
            # Gemma 3/4 activations overflow fp16 (T4); stop instead of producing inf/NaN.
            raise RuntimeError("This GPU has no bf16 support (e.g. T4). Use L4 or better.")
        dtype = torch.bfloat16
    kwargs = {"dtype": dtype, "device_map": {"": 0}}
    config = AutoConfig.from_pretrained(model_id)
    if getattr(config, "audio_config", None) is not None:
        # Images only: do not load the audio tower (Gemma 4 / MedGemma 2). Saves GPU memory so E4B fits an L4.
        config.audio_config = None
        kwargs["config"] = config
    if mode == "qlora":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    elif mode != "bf16":
        raise ValueError(f"Unknown mode {mode}")
    return AutoModelForImageTextToText.from_pretrained(model_id, **kwargs), dtype


def prepare_qlora(model):
    """Freeze a 4-bit base model and enable gradient checkpointing for LoRA training.

    Same steps as ``peft.prepare_model_for_kbit_training`` with one difference: embedding tables keep the
    dtype they were loaded in. PEFT casts every half-precision parameter to float32; bitsandbytes does not
    quantise embeddings, and Gemma 4 E4B has about 3.5 billion embedding parameters (token table plus the
    per-layer input table), so that cast alone needs roughly 14 GiB and does not fit a 22 GiB L4. The frozen
    tables are only looked up, so bf16 is enough; norms and other small parameters still go to float32.
    Returns the number of parameters left in half precision.
    """
    import torch

    half = (torch.float16, torch.bfloat16)
    kept = {id(p) for m in model.modules() if isinstance(m, torch.nn.Embedding) for p in m.parameters()}
    left = 0
    for parameter in model.parameters():
        parameter.requires_grad_(False)
        if parameter.dtype in half:
            if id(parameter) in kept:
                left += parameter.numel()
            else:
                parameter.data = parameter.data.to(torch.float32)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    return left


def chat(row, image_mode, with_answer=False):
    images = load_images(row["image_path"], image_mode)
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": prompting.QUESTION})
    messages = [{"role": "user", "content": content}]
    if with_answer:
        messages.append({"role": "assistant", "content": [{"type": "text", "text": prompting.answer(row["labels"])}]})
    return messages


def encode_prompt(processor, row, image_mode):
    return processor.apply_chat_template(chat(row, image_mode), add_generation_prompt=True, tokenize=True,
                                         return_dict=True, return_tensors="pt")


def encode(processor, row, image_mode, max_tokens):
    """Prompt-masked training example whose supervised tokens must decode to the target."""
    import torch

    prefix = encode_prompt(processor, row, image_mode)
    full = processor.apply_chat_template(chat(row, image_mode, with_answer=True), add_generation_prompt=False,
                                         tokenize=True, return_dict=True, return_tensors="pt")
    n, length = prefix["input_ids"].shape[-1], full["input_ids"].shape[-1]
    if length > max_tokens:
        raise ValueError(f"{row['image_id']}: {length} tokens > --max-tokens {max_tokens}")
    if not torch.equal(full["input_ids"][0, :n], prefix["input_ids"][0]):
        raise ValueError("Prompt tokens are not a prefix of the labelled conversation; template changed")
    labels = full["input_ids"].clone()
    labels[:, :n] = -100
    if "attention_mask" in full:
        labels[full["attention_mask"] == 0] = -100
    supervised = processor.tokenizer.decode(labels[labels != -100].tolist(), skip_special_tokens=True)
    if prompting.parse(supervised) != prompting.parse(prompting.answer(row["labels"])):
        raise ValueError(f"{row['image_id']}: supervised tokens {supervised!r} do not decode to the target")
    full["labels"] = labels
    if any(not isinstance(v, torch.Tensor) for v in full.values()):
        raise TypeError("Processor returned a non-tensor input")
    return dict(full)


def image_token_count(processor, encoded):
    """Number of visual soft tokens in an encoded example.

    Gemma 3/4 processors mark them in token_type_ids / mm_token_type_ids (value 1). Counting
    the processor's ``image_token_id`` instead can return the number of images, because that
    id may be the begin-of-image marker.
    """
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in encoded:
            return int((encoded[key] == 1).sum())
    token_id = getattr(processor, "image_token_id", None)
    return None if token_id is None else int((encoded["input_ids"] == token_id).sum())


class Collator:
    def __init__(self, processor, image_mode, max_tokens):
        self.processor, self.image_mode, self.max_tokens = processor, image_mode, max_tokens

    def __call__(self, rows):
        if len(rows) != 1:
            raise ValueError("Use per-device batch size 1 (variable image token counts)")
        return encode(self.processor, rows[0], self.image_mode, self.max_tokens)
