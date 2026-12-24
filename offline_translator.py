import re

import ctranslate2
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer


MODEL_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
MODEL_REVISION = "302d78f00e6fdb50a1064059df7c392b735e9d05"
NLLB_CODES = {"uz": "uzn_Latn", "en": "eng_Latn", "ru": "rus_Cyrl"}


class OfflineTranslator:
    """NLLB modeli orqali kompyuterning o'zida tarjima qiladi."""

    def __init__(self):
        path = snapshot_download(
            MODEL_REPO,
            revision=MODEL_REVISION,
            allow_patterns=[
                "config.json",
                "model.bin",
                "shared_vocabulary.txt",
                "tokenizer.json",
            ],
        )
        self._tokenizer = Tokenizer.from_file(f"{path}/tokenizer.json")
        self._translator = ctranslate2.Translator(
            path, device="cpu", compute_type="int8"
        )

    def translate(self, text, source, target):
        # NLLB bir nechta gapni birga bersa, ba'zilarini tushirib qoldiradi.
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]
        if not sentences:
            return ""
        target_token = NLLB_CODES[target]
        batch = [
            [NLLB_CODES[source]]
            + self._tokenizer.encode(s, add_special_tokens=False).tokens
            + ["</s>"]
            for s in sentences
        ]
        results = self._translator.translate_batch(
            batch,
            target_prefix=[[target_token]] * len(batch),
            beam_size=2,
            no_repeat_ngram_size=4,
        )
        translated = []
        for result in results:
            tokens = [t for t in result.hypotheses[0] if t != target_token]
            ids = [self._tokenizer.token_to_id(t) for t in tokens]
            translated.append(
                self._tokenizer.decode([i for i in ids if i is not None]).strip()
            )
        return " ".join(translated)
