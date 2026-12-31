"""Fine-tune a vision-language action policy with LoRA."""
import argparse
import json
from itertools import groupby
import math
from pathlib import Path
import re

from datasets import Dataset, Image as HFImage
from peft import LoraConfig, PeftModel
from trl import SFTConfig, SFTTrainer
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig, TrainerCallback
import torch

from .common import action_chunk_prompt, load_rows, policy_prompt
from .weighting import action_switch_weights, repetition_weights


class PeriodicCheckpoint(TrainerCallback):
    def __init__(self, interval):
        self.interval = interval

    def on_step_end(self, args, state, control, **kwargs):
        if self.interval > 0 and state.global_step % self.interval == 0:
            control.should_save = True
        return control


class WeightedCollator:
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features):
        batch = self.collator([
            {k: v for k, v in f.items() if k not in {'sample_weight', 'chunk_weights'}}
            for f in features
        ])
        if 'chunk_weights' in features[0]:
            batch['loss_weight'] = self.chunk_token_weights(features, batch['labels'])[:, 1:]
        else:
            batch['loss_weight'] = torch.tensor(
                [f['sample_weight'] for f in features], dtype=torch.float32
            )[:, None]
        return batch

    def chunk_token_weights(self, features, labels):
        weights = torch.ones_like(labels, dtype=torch.float32)
        tokenizer = self.collator.processor.tokenizer
        for feature, target_ids, target_weights in zip(features, labels, weights):
            text = feature['completion'][0]['content'][0]['text']
            actions = list(re.finditer(r'\d+', text))
            factors = feature['chunk_weights']
            if len(actions) != len(factors):
                raise ValueError(f'Expected a decimal action chunk, got {text!r}')
            tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
            token_ids = tokens['input_ids']
            active = (target_ids != -100).nonzero().flatten()
            supervised = target_ids[active].tolist()
            matches = [
                start for start in range(len(supervised) - len(token_ids) + 1)
                if supervised[start:start + len(token_ids)] == token_ids
            ]
            if len(matches) != 1:
                raise ValueError(f'Cannot uniquely align action tokens in completion {text!r}')
            for index, (begin, end) in enumerate(tokens['offset_mapping']):
                for action, factor in zip(actions, factors):
                    if begin < action.end() and end > action.start():
                        target_weights[active[matches[0] + index]] = factor
                        break
        return weights


class WeightedSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        weight = inputs.pop('loss_weight')
        if self.aux_loss_enabled or self.args.loss_type != 'nll' or self.accelerator.num_processes != 1:
            raise ValueError('Weighted loss currently supports single-process dense NLL training')
        inputs['use_cache'] = False
        outputs = model(**inputs, fused_lm_head=True)
        if (outputs.log_probs.ndim != 2 or outputs.log_probs.shape[0] != weight.shape[0]
                or weight.shape[1] not in (1, outputs.log_probs.shape[1])):
            raise ValueError('Weighted loss requires unpacked batch/sequence dimensions')
        denominator = outputs.label_mask.sum() if num_items_in_batch is None else num_items_in_batch
        # Keep TRL's accumulation denominator while scaling the selected targets.
        loss = -(outputs.log_probs * weight.to(outputs.log_probs.device)).sum()
        loss = loss / torch.as_tensor(denominator, device=loss.device).clamp(min=1)
        mode = 'train' if model.training else 'eval'
        valid = outputs.label_mask.sum().clamp(min=1)
        self._metrics[mode]['entropy'].append((outputs.entropy.detach().sum() / valid).item())
        self._metrics[mode]['mean_token_accuracy'].append((outputs.is_top1.sum() / valid).item())
        if mode == 'train':
            self._total_train_tokens += inputs['attention_mask'].sum().item()
        self._metrics[mode]['num_tokens'] = [self._total_train_tokens]
        if return_outputs:
            with torch.no_grad():
                outputs = model(**{k: v for k, v in inputs.items() if k != 'labels'})
            return loss, outputs
        return loss


def build_dataset(root, rows, weights, chunk_size=1, history_size=0, *,
                  stride=None, action_token_decay=False):
    examples = []
    stride = stride if stride is not None else (2 if chunk_size > 1 else 1)
    for _, group in groupby(zip(rows, weights), key=lambda pair: pair[0]['seed']):
        episode = list(group)
        if chunk_size > 1 or history_size:
            if any(row['step'] != idx for idx, (row, _) in enumerate(episode)):
                raise ValueError('Sequence training requires ordered, complete trajectories')
        for idx in range(0, len(episode), stride):
            row, weight = episode[idx]
            history = None
            if history_size:
                history = [previous['action'] for previous, _ in episode[max(0, idx-history_size):idx]]
            if chunk_size > 1:
                prompt = action_chunk_prompt(row.get('game'), row['mission'], chunk_size, history)
                target = ', '.join(step['action'] for step, _ in episode[idx:idx+chunk_size])
            else:
                prompt = policy_prompt(row['mission'], history)
                target = row['action']
            example = {
                'sample_weight': weight,
                'chat_template_kwargs': {'enable_thinking': False},
                'image': str((root / row['image']).resolve()),
                'prompt': [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}],
                'completion': [{'role': 'assistant', 'content': [{'type': 'text', 'text': target}]}],
            }
            if action_token_decay:
                example['chunk_weights'] = [w for _, w in episode[idx:idx + chunk_size]]
            examples.append(example)
    return Dataset.from_list(examples).cast_column('image', HFImage())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/train")
    parser.add_argument("--output", default="outputs/lora")
    parser.add_argument("--model", default="models/Qwen3.5-2B")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--repeat-gamma", type=float, default=0.9,
                        help="Consecutive-action decay factor in (0, 1]; 1 disables decay")
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--gradient-accumulation-steps', type=int, default=4)
    parser.add_argument('--validation', help='Held-out data directory; evaluated with uniform weights')
    parser.add_argument('--max-validation-examples', type=int,
                        help='Evaluate a deterministic, evenly spaced subset of held-out examples')
    parser.add_argument('--init-adapter', help='Initialize from adapter weights, with a fresh optimizer and schedule')
    parser.add_argument('--bf16-lora', action='store_true',
                        help='Keep the frozen base weights in BF16 instead of quantizing them to NF4')
    parser.add_argument('--cpt-chunk-size', type=int, default=1, help='Values above 1 use causal action sequence continuation')
    parser.add_argument('--cpt-stride', type=int, help='Decision-frame stride within each trajectory')
    parser.add_argument('--cpt-action-token-decay', action='store_true',
                        help='Apply each decimal action weight only to its own output tokens')
    parser.add_argument('--cpt-action-switch-weight', type=float, default=1.0,
                        help='Multiplier on the first frame after a decimal button mask changes')
    parser.add_argument('--history-size', type=int, default=0)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--resume-from-checkpoint', help='Restore adapter, optimizer, scheduler and RNG state')
    parser.add_argument('--action-weights', default='{}',
                        help='Action multipliers as JSON or comma-separated pairs, e.g. pickup=4,toggle=1.5')
    parser.add_argument('--save-every-steps', type=int, default=500,
                        help='Additional recovery checkpoints between epoch boundaries; 0 disables')
    args = parser.parse_args()
    if args.cpt_chunk_size < 1 or args.history_size < 0:
        parser.error('Chunk size must be positive and history size must be nonnegative')
    if args.cpt_stride is not None and args.cpt_stride < 1:
        parser.error('Decision-frame stride must be positive')
    if not math.isfinite(args.cpt_action_switch_weight) or args.cpt_action_switch_weight < 1:
        parser.error('Action switch weight must be finite and at least 1')
    weight_switches = args.cpt_action_switch_weight > 1
    weight_action_tokens = args.cpt_action_token_decay or weight_switches
    if weight_action_tokens and args.cpt_chunk_size < 2:
        parser.error('Per-action token weighting requires chunk training')
    if args.max_validation_examples is not None and args.max_validation_examples < 1:
        parser.error('Maximum validation examples must be positive')
    root = Path(args.data)
    rows = load_rows(root / "steps.jsonl")
    if not rows:
        raise ValueError("No expert steps found; run collect first")
    weights = repetition_weights(rows, args.repeat_gamma)
    try:
        action_weights = json.loads(args.action_weights)
    except json.JSONDecodeError:
        try:
            action_weights = dict(part.split('=', 1) for part in args.action_weights.split(',') if part)
            action_weights = {key: float(value) for key, value in action_weights.items()}
        except (ValueError, TypeError) as error:
            raise ValueError(f'Invalid --action-weights: {args.action_weights}') from error
    unknown = set(action_weights) - {'left', 'right', 'forward', 'pickup', 'drop', 'toggle', 'done'}
    if unknown or any(not isinstance(v, (int, float)) or not 0 < v < float('inf') for v in action_weights.values()):
        raise ValueError(f'Invalid action weights: {action_weights}')
    multipliers = [float(action_weights.get(row['action'], 1.0)) for row in rows]
    normalization = sum(w * m for w, m in zip(weights, multipliers)) / sum(weights)
    weights = [w * m / normalization for w, m in zip(weights, multipliers)]
    if weight_switches:
        switches = action_switch_weights(rows, args.cpt_action_switch_weight)
        changed = sum(factor > 1 for factor in switches)
        print(f'Action switch weight {args.cpt_action_switch_weight:g}: {changed}/{len(rows)} training frames',
              flush=True)
        weights = [weight * factor for weight, factor in zip(weights, switches)]
    if not torch.cuda.is_available():
        raise RuntimeError("LoRA training requires an NVIDIA CUDA GPU")
    dataset_kwargs = {
        'stride': args.cpt_stride,
        'action_token_decay': weight_action_tokens,
    }
    data = build_dataset(root, rows, weights, args.cpt_chunk_size, args.history_size, **dataset_kwargs)
    validation = None
    if args.validation:
        val_root = Path(args.validation)
        val_rows = load_rows(val_root / 'steps.jsonl')
        if not val_rows or {r['seed'] for r in rows} & {r['seed'] for r in val_rows}:
            raise ValueError('Validation must be nonempty and use independent seeds')
        validation = build_dataset(
            val_root, val_rows, [1.0] * len(val_rows), args.cpt_chunk_size, args.history_size, **dataset_kwargs
        )
        limit = args.max_validation_examples
        if limit is not None and limit < len(validation):
            validation = validation.select(
                ((2 * index + 1) * len(validation)) // (2 * limit) for index in range(limit)
            )
    print(f'CPT/SFT examples: train={len(data)}, validation={len(validation) if validation is not None else 0}',
          flush=True)
    config = SFTConfig(
        output_dir=args.output, max_length=None, per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps, gradient_checkpointing=True,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.learning_rate, save_strategy="epoch", logging_steps=10,
        report_to="none", remove_unused_columns=False,
        completion_only_loss=True,
        eval_strategy='epoch' if validation is not None else 'no',
        per_device_eval_batch_size=args.batch_size,
        prediction_loss_only=True,
        bf16=True if args.bf16_lora else None,
    )
    quantization = None
    if not args.bf16_lora:
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.float16
        )
    if args.init_adapter:
        base_model = AutoModelForImageTextToText.from_pretrained(
            args.model, dtype=torch.bfloat16, quantization_config=quantization, device_map={'': 0})
        adapter = PeftModel.from_pretrained(base_model, args.init_adapter, is_trainable=True)
        model_kwargs = {'model': adapter, 'processing_class': AutoProcessor.from_pretrained(args.model)}
    else:
        model_kwargs = {
            'model': args.model, 'quantization_config': quantization,
            'peft_config': LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=['q_proj', 'v_proj']),
        }
        if args.bf16_lora:
            config.model_init_kwargs = {'dtype': torch.bfloat16, 'device_map': {'': 0}}
    trainer = WeightedSFTTrainer(args=config, train_dataset=data, eval_dataset=validation, **model_kwargs)
    if args.bf16_lora:
        base_dtype = trainer.model.get_input_embeddings().weight.dtype
        if getattr(trainer.model, 'is_loaded_in_4bit', False) or base_dtype != torch.bfloat16:
            raise RuntimeError(f'Expected an unquantized BF16 LoRA base, found {base_dtype}')
        print('Using unquantized BF16 base weights with LoRA.', flush=True)
    trainer.data_collator = WeightedCollator(trainer.data_collator)
    trainer.add_callback(PeriodicCheckpoint(args.save_every_steps))
    Path(args.output).mkdir(parents=True, exist_ok=True)
    config_name = 'resume_config.json' if args.resume_from_checkpoint else 'run_config.json'
    Path(args.output, config_name).write_text(json.dumps(vars(args), indent=2), encoding='utf-8')
    if args.resume_from_checkpoint:
        state = json.loads(Path(args.resume_from_checkpoint, 'trainer_state.json').read_text(encoding='utf-8'))
        trainer._total_train_tokens = next((entry['num_tokens'] for entry in reversed(state['log_history']) if 'num_tokens' in entry), 0)
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    trainer.save_model(args.output)
    Path(args.output, 'memory.json').write_text(json.dumps({
        'peak_allocated_MiB': torch.cuda.max_memory_allocated() / 2**20,
        'peak_reserved_MiB': torch.cuda.max_memory_reserved() / 2**20,
    }, indent=2), encoding='utf-8')


if __name__ == "__main__":
    main()
