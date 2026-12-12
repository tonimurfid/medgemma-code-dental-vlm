"""CPU end-to-end test of train -> checkpoint -> resume -> evaluate with a tiny random Gemma 3.

The real gated processor is replaced by a character-level stand-in that emits the same
inputs Gemma 3 expects (image soft tokens, token_type_ids, pixel_values). This checks the
Trainer wiring, prompt masking, sampler, resume and evaluation code paths, not the real
processor (that is the job of panoramic.smoke on Colab).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import peft  # noqa: F401
    import torch
    import transformers
    from transformers import BatchFeature, Gemma3Config
except ImportError:  # optional heavy dependencies
    torch = None

IMAGE_SIZE, PATCH, MM_TOKENS = 56, 14, 16
BOI, IMG, EOI, EOS, PAD = 3, 4, 5, 1, 0


class FakeTokenizer:
    padding_side = "right"
    eos_token_id = EOS
    pad_token_id = PAD

    def encode(self, text):
        return [ord(c) + 10 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        ids = ids.tolist() if hasattr(ids, "tolist") else ids
        return "".join(chr(i - 10) for i in ids if i >= 10 and i - 10 < 0x110000)


class FakeProcessor:
    image_token_id = IMG

    def __init__(self):
        self.tokenizer = FakeTokenizer()

    def apply_chat_template(self, messages, add_generation_prompt=False, **_):
        ids, types, pixels = [2], [0], []
        for message in messages:
            ids += self.tokenizer.encode(f"<{message['role']}>")
            types += [0] * (len(ids) - len(types))
            for part in message["content"]:
                if part["type"] == "image":
                    image = part["image"].resize((IMAGE_SIZE, IMAGE_SIZE)).convert("RGB")
                    pixels.append(torch.tensor(list(image.tobytes()), dtype=torch.float32)
                                  .view(IMAGE_SIZE, IMAGE_SIZE, 3).permute(2, 0, 1) / 255)
                    ids += [BOI] + [IMG] * MM_TOKENS + [EOI]
                    types += [0] + [1] * MM_TOKENS + [0]
                else:
                    ids += self.tokenizer.encode(part["text"])
                    types += [0] * (len(ids) - len(types))
            if message["role"] == "assistant":
                ids += [EOS]
                types += [0]
        if add_generation_prompt:
            ids += self.tokenizer.encode("<assistant>")
            types += [0] * (len(ids) - len(types))
        out = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
               "token_type_ids": torch.tensor([types])}
        if pixels:
            out["pixel_values"] = torch.stack(pixels)
        return BatchFeature(out)

    def decode(self, ids, skip_special_tokens=True):
        return self.tokenizer.decode(ids)

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "fake_processor.json").write_text("{}")


def tiny_config(*_, **__):
    config = Gemma3Config()
    config.vision_config.image_size = IMAGE_SIZE
    config.vision_config.patch_size = PATCH
    config.mm_tokens_per_image = MM_TOKENS
    config.text_config.vocab_size = 1200
    config.image_token_id = IMG
    config.boi_token_index, config.eoi_token_index = BOI, EOI
    config.text_config.pad_token_id, config.text_config.eos_token_id = PAD, EOS
    return config


@unittest.skipIf(torch is None, "torch/transformers/peft not installed")
class TinyTrainingTest(unittest.TestCase):
    def test_train_resume_evaluate(self):
        import panoramic_fixtures
        from panoramic import evaluate, modeling, prepare, train

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(modeling, "load_processor", lambda *a, **k: FakeProcessor()), \
                mock.patch.object(transformers.AutoConfig, "from_pretrained", tiny_config):
            tmp = Path(tmp)
            extracted = panoramic_fixtures.build(tmp / "extracted")
            prepare.main(["--from-extracted", str(extracted), "--out", str(tmp / "drive"), "--work",
                          str(tmp / "work"), "--max-side", "64"])
            out = tmp / "run"
            common = ["--model", "medgemma15", "--run-name", "t", "--data-dir", str(tmp / "drive"),
                      "--local-data", str(tmp / "local"), "--out", str(out), "--tiny-random", "--save-steps", "1",
                      "--grad-accum", "1", "--limit-val", "2", "--max-tokens", "2048"]
            train.main(common + ["--max-steps", "2"])
            self.assertTrue((out / "checkpoint-2").exists())
            with self.assertRaises(SystemExit):  # refuses to overwrite a run without --resume
                train.main(common + ["--max-steps", "3"])
            adapter = train.main(common + ["--max-steps", "3", "--resume"])
            config = json.loads((adapter / "run_config.json").read_text())
            self.assertEqual(config["result"]["global_step"], 3)
            self.assertEqual(config["sampling"]["strategy"], "sqrt_inverse")
            result = evaluate.main(["--adapter", str(adapter), "--data-dir", str(tmp / "drive"), "--local-data",
                                    str(tmp / "local"), "--out-dir", str(tmp / "results"), "--limit", "2",
                                    "--bootstrap", "5", "--max-new-tokens", "4",
                                    "--sets", "panoradent:test", "dentex:all"])
            self.assertEqual(set(result["results"]), {"panoradent:test", "dentex:all"})
            saved = json.loads((tmp / "results" / "run.json").read_text())
            self.assertEqual(len(saved["results"]["dentex:all"]["predictions"]), 2)
            shuffled = evaluate.main(["--adapter", str(adapter), "--data-dir", str(tmp / "drive"), "--local-data",
                                      str(tmp / "local"), "--out-dir", str(tmp / "results"), "--limit", "2",
                                      "--bootstrap", "0", "--max-new-tokens", "2", "--image-control", "shuffled",
                                      "--sets", "mopg7:test"])
            self.assertEqual(shuffled["name"], "run_shuffled")


@unittest.skipIf(torch is None, "torch/transformers/peft are not installed")
class PrepareQloraTest(unittest.TestCase):
    def test_embeddings_keep_half_precision_and_everything_is_frozen(self):
        from panoramic import modeling

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(10, 4)
                self.norm = torch.nn.LayerNorm(4)
                self.proj = torch.nn.Linear(4, 4)
                self.calls = []

            def enable_input_require_grads(self):
                self.calls.append("inputs")

            def gradient_checkpointing_enable(self):
                self.calls.append("checkpointing")

        model = Tiny().to(torch.bfloat16)
        left = modeling.prepare_qlora(model)
        self.assertEqual(left, 40)
        self.assertEqual(model.embed.weight.dtype, torch.bfloat16)
        self.assertEqual(model.norm.weight.dtype, torch.float32)
        self.assertEqual(model.proj.weight.dtype, torch.float32)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertEqual(model.calls, ["inputs", "checkpointing"])


if __name__ == "__main__":
    unittest.main()
