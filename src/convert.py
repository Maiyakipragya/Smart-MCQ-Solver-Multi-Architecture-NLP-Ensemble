import torch
from transformers import AutoModelForMultipleChoice, AutoTokenizer

model = AutoModelForMultipleChoice.from_pretrained("model")
tokenizer = AutoTokenizer.from_pretrained("model")

model.half()  # convert to fp16, roughly halves file size

model.save_pretrained("model_fp16")
tokenizer.save_pretrained("model_fp16")
print("done")