# -*- coding: utf-8 -*-
"""
morofolojik analiz kelimelerin yapısını inceleyerek dilbilgisel özelliklerini belirler
Kullanım alanları:
    dil öğrenme araçları
    doğal dil işleme
    otomatik çeviri
    örneğin kitaplar kitap ->kök -lar-> ek ayrılması
"""
import spacy
nlp=spacy.load("en_core_web_sm")

#incelenecek olan kelimeler
word="went"

#kelimeyi nlp işleminden geçir
doc=nlp(word)

for token in doc:
    print( f"text : {token.text}" )#kelimein kendisi
    print(f"lemma: {token.lemma_}") #kelimenin kökü
    print(f"POS: {token.pos_}") #kelimenin dilbilgisel özelliği
    print(f"Tag: {token.tag_}") #kelimenin detaylı dil bilgisel özelliği
    print(f"Dependency: {token.dep_}")#kelimenin cümledeki rolü (kök, nesne vb...)
    
    print(f"Shape :{token.shape_}")#kelimenin karakter yapısı
    print(f"is alpha: {token.is_alpha}")#is alpha kelimenin yalnızca alfabetik karakter mi olup olmadıgını bulur
    print(f"IS stop : {token.is_stop}")#stop word mu degil mi
    print(f"morfoloji: {token.morph}")#kelimein morg-folojik özellliklerini verir . çoğul eki vb..
    print(f"Is plural :{'Number =Plur' in token.morph}")#kelimein çoğul olup olmadıgı
    