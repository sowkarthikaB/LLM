import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline


tokenizer = AutoTokenizer.from_pretrained("google/flan-ul2", trust_remote_code=True)
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-ul2", dtype='auto', device_map='cuda',
                                              trust_remote_code=True)

generator= pipeline('text-generation',
                   model=model, tokenizer=tokenizer, return_full_text=False,
                   max_new_tokens=500, do_sample=False)
messages = [{'role':'user',
             'content':'what is photosynthesis'}]
output=generator(messages)
print(output[0]['generated_text'])