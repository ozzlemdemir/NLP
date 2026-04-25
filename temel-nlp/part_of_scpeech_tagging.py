# -*- coding: utf-8 -*-
"""
 metin parçası etiketleme
 
 metindeki her bir kelimenin dilbilgisek kategorisini belirleyerek cümlelerin dil yapısını analiz etmeyi sağlar
 kullanım alanları:
     doğal dil işleme
     makine çevirisi 
     sözcük türü analizi 
"""
import spacy

nlp=spacy.load("en_core_web_sm")
sentence1="what is the weather like today or tomorrow"
doc1=nlp(sentence1)

for token in doc1:
    print(token.text, token.pos_)
    

