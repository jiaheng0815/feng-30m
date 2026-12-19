from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_dir = Path(__file__).resolve().parent / "v5" / "5.0"

tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForCausalLM.from_pretrained(
    model_dir,
    torch_dtype="auto",   # 按保存精度加载；若想强制FP32可写 torch.float32
    device_map="auto"
)
model.eval()

messages = [{"role": "user", "content": "你好"}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)
outputs = model.generate(
    **inputs,
    max_new_tokens=64,
    do_sample=False,
    repetition_penalty=1.25,
    no_repeat_ngram_size=6,
    pad_token_id=3,
    eos_token_id=[0, 2],  # 0=<|endoftext|>, 2=<|im_end|>：对话轮在 im_end 结束
)
new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
# 先按原文解码，再按轮结束/开始标记截断；不要先 skip_special_tokens=True。
answer = tokenizer.decode(new_tokens, skip_special_tokens=False)
answer = answer.split("<|im_end|>")[0].split("<|im_start|>")[0].strip()
print(answer)
