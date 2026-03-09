from transformers import AutoTokenizer, AutoModelForCausalLM

model_id = "google/gemma-3-270m"

print(f"Loading {model_id}...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")

while True:
    prompt = input("\nYou: ")
    if prompt.lower() in ("quit", "exit"):
        break
    
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=200, do_sample=True, temperature=0.7)
    print("Bot:", tokenizer.decode(outputs[0], skip_special_tokens=True))   