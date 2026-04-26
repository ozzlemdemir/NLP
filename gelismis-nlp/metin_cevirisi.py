# -*- coding: utf-8 -*-
"""
MAKİNE ÇEVİRİSİ TRANSLATİON

METİNLERİ DİLBİLGİSEL OLARAK MANTIKLI ÇEVİRME İŞLEMİ 
ÇALIŞMA YÖNTEMLERİ :
    KURAL TABANLI 
    İSTATİKSEL MAKİNE ÇEVİRİSİ
    NÖRAL MAKİNE ÇEVİRİSİ: WİTH BİG DATA : DOĞAL AKICI : AMA İŞLEM YUKU COK
        Seq2Seq modelleri
        Transformers
        
"""
from transformers import MarianMTModel, MarianTokenizer
model_name="Helsinki-NLP/opus-mt-en-fr"
tokenizer=MarianTokenizer.from_pretrained(model_name)
model=MarianMTModel.from_pretrained(model_name)


text="What is your name?"

#encode edelim ve modele input olarak verelim
translated_text=model.generate(**tokenizer(text, return_tensors="pt",padding=True))


#translated text metne dönüştürülür
translated_text=tokenizer.decode(translated_text[0],skip_special_tokens=True)
print(f"Translated_Text: {translated_text}")