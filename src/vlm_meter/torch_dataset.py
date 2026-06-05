from __future__ import annotations

from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from .data import normalize_record, sample_answer
from .metrics import parse_reading
from .prompts import CANONICAL_PROMPT, build_train_messages, format_answer


class MeterDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        base_dir: str | Path,
        processor,
        prompt: str = CANONICAL_PROMPT,
        normalize_labels: bool = True,
    ):
        self.records = records
        self.base_dir = Path(base_dir)
        self.processor = processor
        self.prompt = prompt
        self.normalize_labels = normalize_labels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        record = self.records[idx]
        image = Image.open(self.base_dir / record["image"]).convert("RGB")

        if self.normalize_labels:
            record = normalize_record(record, self.prompt)

        answer = _answer_text(record)
        messages = build_train_messages(answer, self.prompt)
        text = self.processor.apply_chat_template(messages, tokenize=False)
        inputs = self.processor(images=image, text=text, return_tensors="pt")
        inputs = {key: value.squeeze(0) for key, value in inputs.items()}
        inputs["labels"] = self._assistant_only_labels(inputs["input_ids"], answer)
        return inputs

    def _assistant_only_labels(self, input_ids, answer: str):
        labels = input_ids.clone()
        labels[:] = -100
        assistant_ids = self.processor.tokenizer(
            answer,
            add_special_tokens=False,
        )["input_ids"]
        if assistant_ids:
            labels[-len(assistant_ids) :] = input_ids[-len(assistant_ids) :]
        return labels


def _answer_text(record: dict) -> str:
    reading = parse_reading(sample_answer(record))
    if reading is None:
        raise ValueError(f"Cannot parse label for image: {record.get('image', '')}")
    return format_answer(reading.temperature, reading.humidity)
