#N-Gram Modelleri nedir?
'''
Bir dil modelinde kullanılan kelime veya karakter dizisinin uzunluğunu belirten terimdir.
N gram modelleri metinleri n kelimelik n karakterlik kısımlara bölerek analiz eder.

"Bu bir örnek metindir"

unigram n=1 :
      ['Bu','bir','örnek','metindir']  
Bi gram n=2:
      ['Bu bir','bir örnek','örnek metindir']
Trigram n=3:
      ['Bu bir örnek','bir örnek metindir']
      
kullanım alanları:
    metin modelleme, metin sınıflandırma , metin üretimi ,metin benzerliği. bir kelimeden sonra ne gelecek vb...
'''
#import libraries
from sklearn.feature_extraction.text import CountVectorizer
#örnek metin oluştur
documents=[
    "Bu çalışma NGram çalışmasıdır."
    "Bu çalışma Doğal Dil işleme çalışmasıdır."
    ]
#unigram-bigram-trigram implementasyonu
vectorizer_unigram=CountVectorizer(ngram_range=(1,1))
vectorizer_bigram=CountVectorizer(ngram_range=(2,2))
vectorizer_trigram=CountVectorizer(ngram_range=(3,3))

#♥unigram
X_unigram=vectorizer_unigram.fit_transform(documents)
unigram_features=vectorizer_unigram.get_feature_names_out()
#bigram
X_bigram=vectorizer_bigram.fit_transform(documents)
bigram_features=vectorizer_bigram.get_feature_names_out()
#trigram
X_trigram=vectorizer_trigram.fit_transform(documents)
trigram_features=vectorizer_trigram.get_feature_names_out()
#sonucların incelenmesi
