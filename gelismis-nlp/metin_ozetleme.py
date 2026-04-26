# -*- coding: utf-8 -*-
"""
METİN ÖZETLEME
    ÖZELLEŞTİRİLMİŞ ÖZETLEME
    ÖZGÜN ÖZETLEME
"""

from transformers import pipeline
#özetleme pipline yukle

summarizer=pipeline("summarization")

text="sfkandwknwdncamdnsmavndwfndwfwjerjfwekjdwıefözoe" #buraya sonr ametin bulursun

#metni özetleme
summary = summarizer(
    text,
    max_lenght= 90
    min_lenght=45
    do_sample=True
    
    )

print(summary[0]){"summary_text"}