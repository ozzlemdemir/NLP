# -*- coding: utf-8 -*-
"""
Created on Sun Apr 26 10:58:00 2026

@author: Lenovo
"""

from transformers import GPT2Tokenizer, GPT2HeadModel
import torch

import warnings
warnings.filterwarnings("ignore")

model_name="gpt2"

tokenizer= GPT2Tokenizer.from_pretrained(model_name)
model=GPT2HeadModel.from_pretrained(model_name)

def generate_answer(context,question):
    
    input_text=f"Question :{question}, Context : {context}. Please answer the question according to context"
    
    #tokenizer
    inputs=tokenizer.encode(input_text,return_tensors="pt")
    
    #modeli çalıştır
    with torch.no_grad():
        outputs=model.generate(inputs, max_lenght=500)
        
    #üretilen yaniti decode edelim
    answer=tokenizer.decode(outputs[0],skip_special_tokens=True) #merhaba<EOS><PAD> -> bunları görmemek için
    
    #yanitları ayikla
    answer= answer.split("Answer:"[-1].strip())
    
    return answer
    
question ="What is the capital of France"
context="France, offically the French REpublic, is a country whose capital is Paris"

answer=generate_answer(context, question)
    
    
    