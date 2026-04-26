# -*- coding: utf-8 -*-
"""
soru cevaplama:
    bir sistemin doğal dilde sorular sorulara dayalı olarak doğru cevaplar vermesini sağlar
    BERT ve GPT kullanarak inşaa edilir
    
"""
from transformers import BertTokenizer, BertForQuestionAnswering 
import torch

import warnings #gereksiz uyarıları kapatır
warnings.filterwarnings("ignore")

#squad veri seti üzerinde fine tune yapılmış bert dil modeli
model_name="bert-Large-uncased-whole-world-masking-finetuned-squad"

#bert tokenizer
tokenizer=BertTokenizer.from_pretrained(model_name)

#soru-cevaplama görevi için  ince ayar yapılmıs bert modeli
model= BertForQuestionAnswering.from_pretrained(model_name)

#cevapları tahmin eden fonksiyon
def predict_answer(context, question):
    """
    context=metin
    question=soru
    Amac: Metin içerisinden questionu bulmak
    
    1- Tokenize
    2- Metnin içerisinde soruyu ara 
    3- metnin içerisinde sorunun cevabının nerelerde olabileceğinin skorlarını return etti
    4- Skorlardan tokenlerin indexlerini hesapladık
    5- Tokenlerı yan cevapları bulduk
    6- Okunabilir olması için tokenlardan stringe çevirdik
    
    """
    #metni ve soruyu tokenlera ayıralım ve modele uygun hale getirelim
    encoding= tokenizer.encode_plus(question,context, return_tensors="pt", max_lenght=512,truncation=True)#çıktı pytorch tensorları formatında olacak max 512 token işleyecek
    
    #giriş tensorlarını hazırla
    input_ids=encoding["input_ids" ]#tokenlerin id
    attention_mask=encoding["attention_mask"]#hangi tokenlerin dikkate alınacağını belirler
    
    #modelin calıstır ve skorları hesapla
    with torch.no_grad():#hesaplama sırasında gradyanları hesaplama devre dışı
        start_scores, end_scores=model(input_ids,attention_mask=attention_mask,return_dict=False)
        
    #en yuksek olasılıga shaip start ve end indexlerini hesaplar 
    start_index= torch.argmax(start_scores,dim=1).item() #baslangıc indexs
    end_index=torch.argmax(end_scores,dim=1).item() #bitiş indexi
        
    #token idlerini kullanarak cevap metnini elde edelim
        
    answer_tokens = tokenizer.convert_ids_to_tokens(input_ids[0][start_index:end_index+1])
    
    #tokenleri birleştir ve okunur hale getir
    answer=tokenizer.convert_tokens_to_string(answer_tokens)
    
    return answer
    
    
question ="What is the capital of France"
context="France, offically the French REpublic, is a country whose capital is Paris"

answer=predict_answer(context, question)
    
    