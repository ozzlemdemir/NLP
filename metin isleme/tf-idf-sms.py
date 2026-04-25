#import libraries
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
#veri seti yükle
df = pd.read_csv("spam.csv", encoding='ISO-8859-1')


#veri temizleme bloğunu yaz
#tf-idf
vectorizer= TfidfVectorizer()
x=vectorizer.fit_transform(df.text)
#kelime kümesini incele
feature_names=vectorizer.get_feature_names_out()
tfidf_score= x.mean(axis=0).A1

#tfidf skorlarını içeren df oluştur
df_tfidf=pd.DataFrame({"word": feature_names,"tf-idf_score": tfidf_score})
                      )
#sonucları incele ve sirala
df_tfidf_sorted=df_tfidf.sort_values(bt="tfidf_score",ascending=False)
