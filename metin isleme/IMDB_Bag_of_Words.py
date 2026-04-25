#import libraries
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import re
from collections import Counter

#veri setinin içeriye aktarılması
df=pd.read_csv("IMDB Dataset.csv")
#metin verilerini alalım
documents=df["review"]
labels= df["sentiment"] #positif veya negatif

#veri temizleme 
def clean_text(text):
    #buyuk kucuk harf çevirme
    text=text.lower()
    #rakamları temizleme
    text=re.sub(r"\d", "", text)
    #özel karakterlerin kaldırılması
    text=re.sub(r"[^\w\s]","",text)
    #kısa kelimelerin temizlenmesi
    text=" ".join([word for word in text.split() if len(word)>2])
    return text 
#metinleri temizleme
clenead_document=[clean_text(row) for row in documents]

#bag of words
#vectorizer tanımla
vectorizer=CountVectorizer()
#metinleri -> sayısal hale getir
x=vectorizer.fit_transform(clenead_document)
#kelime kümesi göster
feature_names=vectorizer.get_feature_names_out()
#vector temsilini data frame haline getir
vector_temsili= x.toarray()
#kelime frekanslarıı göster

print(f"kelime kümesi:{feature_names} ")
print(f"vector_temsili: {vector_temsili}")


