# -*- coding: utf-8 -*-
"""
kelime anlamı belirsizliği giderme
word sense disagmiguation , bir kelimenin farklı anlamları arasından doğru olanı bağlama göre seçme işlemidir
makine çevirisi, arama motorları, doğal dil işleme
çay ; içecek mi küçük akarsu mu ?
"""


import nltk 
from nltk.wsd import lesk #kelimenin anlamı belrilemede çevredeki keliemeri karşılaştırarak sözlükten bulan kutuphane

#gerekli nltk paketlerini indir
nltk.download("wordnet")
nltk.download("own-1.4")
nltk.download("punkt")

#cümle 1
s1="I go to the bank deposit money"
w1="bank"

sense1= lesk(nltk.word_tokenize(s1),w1) #input olarak hazırladık sense1 i 
print(f"cümle 1: {s1}")
print(f"word: {w1}")
print(f"Sense : {sense1.definition}")


s2= "the river bank is flooded after the heavy rain"
w2= "bank"
sense2= lesk(nltk.word_tokenize(s2),w2)
print(f"cümle 2: {s2}")
print(f"word: {w2}")
print(f"Sense : {sense2.definition}")
