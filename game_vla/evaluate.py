"""Run a LoRA policy in unseen MiniGrid episodes."""
import argparse
import json

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image

from .common import ENV_ID, PROMPT, action_from_text, make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", default="outputs/lora")
    parser.add_argument("--model", default="models/Qwen3.5-2B")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed-start", type=int, default=10000)
    parser.add_argument("--env", default=ENV_ID)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation expects a CUDA GPU")
    processor = AutoProcessor.from_pretrained(args.model)
    base = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=torch.float16, device_map="auto")
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    successes = 0
    lengths = []
    for seed in range(args.seed_start, args.seed_start + args.episodes):
        env = make_env(args.env)
        try:
            obs, _ = env.reset(seed=seed)
            for step in range(env.unwrapped.max_steps):
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT.format(mission=obs["mission"])}]}]
                text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                inputs = processor(text=[text], images=[Image.fromarray(obs["image"])], return_tensors="pt").to(model.device)
                with torch.inference_mode():
                    output = model.generate(**inputs, max_new_tokens=5, do_sample=False)
                answer = processor.batch_decode(output[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
                action = action_from_text(answer)
                if action is None:
                    break
                obs, reward, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    successes += int(terminated and reward > 0)
                    lengths.append(step + 1)
                    break
        finally:
            env.close()
    print(json.dumps({"episodes": args.episodes, "successes": successes, "success_rate": successes / args.episodes, "finished_lengths": lengths}))


if __name__ == "__main__":
    main()
