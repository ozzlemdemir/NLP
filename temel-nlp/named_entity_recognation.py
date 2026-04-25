# -*- coding: utf-8 -*-
"""
varlık isimi tanima: metin(cumle) -> metin içerisinde bulunan varlık isimlerini tanimla
"""
#import libraries
import pandas as pd
import spacy

#spacy modeli ile varlık isimi tanimla

nlp=spacy.load("en_core_web_sm") #spacy kutuphanesi ingilizce dil modeli 
content="Alice works at Amazon and lives in London. She visited the British Museum last weekend."

doc=nlp(content)# bu isime metindeki varlıkları analiz eder

for ent in doc.ents:
    #ent.text: varlık ismi (Alice, Amazon...)
    #ent.start_char ve ent.end_char : varlıgın metindeki başlangıc ve bitiş karakterleri
    #ent.label : varlık türü
    #print(ent.text, ent.start_char, ent.end_char, ent.label_)
    print(ent.text, ent.label_)
#ent.lemma_ : varlığın kök hali
entities =[(ent.text, ent.label_, ent.lemma_) for ent in doc.ents]
#varlık listesini pandas df e çevir
df=pd.DataFrame()(entities,columns=["text","type","len"])