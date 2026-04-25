'''
TF: tERM Frequency :bir kelimein bir belgede ne kadar sık geçtğini ölçer.
IDF: Inverse Document Frequency : Bir kelimenin tüm belgelerdeki yaygınlığını ölçer. Bir kelime çok belgede geçiyorsa 
çok fayda sağlamaz. Matematiksel Hesaplama Yöntemleri vardır.
'''


#import libraries
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


#örnek belge oluştur

documents=[
    "köpek çok tatlı bir hayvandır",
    "köpek ve kuşlar çok tatlı hayvvanlardır.",
    "inekler süt üretirler."
    ]
#vectorizer tanımla
tfidf_vectorizer=TfidfVectorizer()
#metinleri sayısal hale çevir
x=tfidf_vectorizer.fit_transform(documents)
#kelime kümesini incele
feature_names=tfidf_vectorizer.get_feature_names_out()
#vector temsilini incele
vector_temsili=x.toarray()
df_tfidf=pd.DataFrame(vector_temsili,columns=feature_names)
#ortalama tf idf degerlerinini inceleme
tf_idf= df_tfidf.mean(axis=0)