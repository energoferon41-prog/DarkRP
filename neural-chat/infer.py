import json
import os
import requests
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as f:
    event = json.load(f)
issue = event["issue"]
url = f'https://api.github.com/repos/{os.environ["GITHUB_REPOSITORY"]}/issues/{issue["number"]}/comments'
headers = {"Authorization": f'Bearer {os.environ["GH_TOKEN"]}', "Accept": "application/vnd.github+json"}
r = requests.get(url, headers=headers, params={"per_page": 100}, timeout=30)
r.raise_for_status()
messages = [{"role": "system", "content": "You are a helpful assistant. Reply in the user's language."}]
messages.append({"role": "user", "content": (issue.get("body") or "Hello")[:4000]})
for c in r.json():
    body = c.get("body") or ""
    if body.startswith("**Neural Chat**"):
        messages.append({"role": "assistant", "content": body.split("\n", 1)[-1].strip()[:4000]})
    elif c["user"]["login"] == os.environ["GITHUB_REPOSITORY"].split("/")[0]:
        messages.append({"role": "user", "content": body[:4000]})
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
torch.set_num_threads(4)
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
model.eval()
prompt = tokenizer.apply_chat_template(messages[-9:], tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
with torch.inference_mode():
    output = model.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7, top_p=0.9, pad_token_id=tokenizer.eos_token_id)
answer = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
r = requests.post(url, headers=headers, json={"body": "**Neural Chat**\n\n" + (answer or "(empty response)")}, timeout=30)
r.raise_for_status()
