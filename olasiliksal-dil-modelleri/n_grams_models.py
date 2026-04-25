#import librariries
import nltk
from nltk.util import ngrams
from nltk.tokenize import word_tokenize

from collections import Counter


#örnek veri seti oluştur
corpus=[
        "I love apple ",
        "I love him",
        "I love NLP",
        "You love me ",
        "He loves apple",
        "They love apple",
        "I love you and you love me "
        
        ]

""" 

prblem tanımı : 
    dil modeli yapmak istiyoruz
    amac 1 kelimeden sonra gelecek kelimeyi tahmin etmek: matin türetmek oluşturmak
    bunun için n gram dil modelini kullanicazzzzzz

"""

#verileri token haline getir
tokens=[word_tokenize(sentence.lower()) for sentence in corpus]


#bigram
bigrams=[]
for token_list in tokens:
    bigrams.extend(list(ngrams(token_list, 2)))

bigrams_freq=Counter(bigrams)


#trigram
trigrams=[]
for token_list in tokens:
    trigrams.extend(list(ngrams(token_list, 3)))

trigrams_freq=Counter(trigrams)

#model-testing

#%i love bigramından sonra you veya apple kelimelerinin gelme olasılıklarını hesaplayalım 

bigram=("i","love")#yıple hedef bigram

#i love you olma olasılığı
prob_you=trigrams_freq[("i","love","you")]/bigrams_freq[bigram]
print(f"you kelimesinin gelme olasıığı: {prob_you}")


#i love apple olma olasılığı 
prob_apple=trigrams_freq[("i","love","apple")]/bigrams_freq[bigram]
print(f"apple kelimesinin gelme olasıığı: {prob_apple}")

