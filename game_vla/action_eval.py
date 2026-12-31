"""Measure greedy action prediction quality, including per-action recall."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from .common import ACTION_NAMES, PROMPT, action_from_text, load_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--episodes', type=Path, required=True)
    parser.add_argument('--adapter', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16)
    args = parser.parse_args()

    root = args.data
    rows = load_rows(root / 'steps.jsonl')
    episodes = {r['seed']: r for r in load_rows(args.episodes)}
    locked_seeds = {seed for seed, e in episodes.items() if e['all_matching_doors_locked']}
    model_path = 'models/Qwen3.5-2B'
    processor = AutoProcessor.from_pretrained(model_path)
    base = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={'': 0})
    model = PeftModel.from_pretrained(base, args.adapter).eval()

    confusion = {label: Counter() for label in ACTION_NAMES}
    locked_confusion = {label: Counter() for label in ACTION_NAMES}
    invalid = 0
    batch_size = args.batch_size
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        conversations = []
        for row in chunk:
            with Image.open(root / row['image']) as source:
                image = source.convert('RGB')
            conversations.append([{'role': 'user', 'content': [
                {'type': 'image', 'image': image},
                {'type': 'text', 'text': PROMPT.format(mission=row['mission'])},
            ]}])
        inputs = processor.apply_chat_template(
            conversations, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True, return_tensors='pt',
            processor_kwargs={'padding': True},
        ).to(model.device)
        with torch.inference_mode():
            ids = model.generate(**inputs, max_new_tokens=5, do_sample=False)
        answers = processor.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for row, answer in zip(chunk, answers):
            predicted = action_from_text(answer) if answer.strip() else None
            if predicted is None:
                invalid += 1
                predicted_name = '<invalid>'
            else:
                predicted_name = ACTION_NAMES[predicted]
            confusion[row['action']][predicted_name] += 1
            if row['seed'] in locked_seeds:
                locked_confusion[row['action']][predicted_name] += 1
        if (start // batch_size) % 100 == 0:
            print(f'{min(start + len(chunk), len(rows))}/{len(rows)}', flush=True)

    def summarize(matrix):
        result = {}
        for label in ACTION_NAMES:
            tp = matrix[label][label]
            support = sum(matrix[label].values())
            predicted = sum(values[label] for values in matrix.values())
            result[label] = {
                'support': support,
                'predicted': predicted,
                'correct': tp,
                'recall': tp / support if support else None,
                'precision': tp / predicted if predicted else None,
            }
        return result

    total = sum(sum(c.values()) for c in confusion.values())
    correct = sum(confusion[label][label] for label in ACTION_NAMES)
    report = {
        'samples': total,
        'exact_action_accuracy': correct / total if total else 0,
        'invalid_predictions': invalid,
        'all_actions': summarize(confusion),
        'locked_target_episodes': len(locked_seeds),
        'locked_target_subset': summarize(locked_confusion),
        'confusion': {k: dict(v) for k, v in confusion.items()},
        'locked_confusion': {k: dict(v) for k, v in locked_confusion.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k in ('samples', 'exact_action_accuracy', 'invalid_predictions', 'all_actions', 'locked_target_episodes', 'locked_target_subset')}, indent=2))


if __name__ == '__main__':
    main()
