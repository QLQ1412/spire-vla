"""Local Qwen first-token benchmark. Excludes disk I/O, sampling and gameplay."""
import json
import statistics
import sys
import time
from pathlib import Path
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration


@torch.inference_mode()
def main(batch):
    model_path = "models/Qwen3.5-2B"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, device_map={"": "cuda:0"}).eval()
    data = [json.loads(x) for x in (batch/"mouse.jsonl").read_bytes().splitlines()]
    frames = [Image.open(batch/r["image"]).convert("RGB") for r in data[:10]]
    prompt = processor.apply_chat_template([{"role":"user","content":[
        {"type":"image"},{"type":"text","text":"选择下一张牌及目标，或结束回合。"}]}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False)
    results = []
    for w,h in [(640,352),(960,544),(1280,704),(1920,1088)]:
        times = []
        torch.cuda.reset_peak_memory_stats()
        for i in range(12):
            torch.cuda.synchronize()
            t = time.perf_counter()
            frame = frames[i%len(frames)].resize((w,h), Image.Resampling.BILINEAR)
            inputs = processor(text=[prompt], images=[frame], return_tensors="pt").to("cuda")
            torch.cuda.synchronize()
            start = time.perf_counter()
            token = model(**inputs, use_cache=False, logits_to_keep=1).logits[0,-1].argmax().item()
            end = time.perf_counter()
            if i >= 2:
                times.append([(start-t)*1000,(end-start)*1000,(end-t)*1000])
        row = dict(size=[w,h], visual_tokens=int(inputs.image_grid_thw.prod().item()//4),
                   median_ms=dict(zip(["preprocess","forward","total"],map(statistics.median,zip(*times)))),
                   max_ms=max(x[2] for x in times), peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                   trials=len(times), gpu=torch.cuda.get_device_name())
        print(row,flush=True)
        results.append(row)
        (batch/"latency.json").write_text(json.dumps(results,indent=2),encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
