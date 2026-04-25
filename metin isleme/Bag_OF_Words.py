#metin temsili : metni sayısal veya başka formatla temsil etme işlemidir. Bilgisayarların metni anlayabikes ve analiz etmesi için gereklidir.
#nlp pipeline de feature enginerring kısmına denk gelir. Model eğitimini yapabilmek için yaoarız
#Bag of Words- TF-IDF N-Gram Word Embedding Transformers Tabanlı metin temsili gibi türeleri vardır.



#BAG OF WORDS : Temel metin temsili yönletim. Metinleri sayısal değerlere dönüştürür. Kelimeleri frekanslarına göre bir çantada tutar. 
''' 
Örneğin:
    kelime kümesi oluşturma- kelime frekansı hesaplama- vektör temsili
    cümle1= kedi evde Kelime kümesi: ["kedi", "evde", "bahçede"]
     kelime Frekansı "kedi evde" 
     "kedi":1
     "evde":1
     "bahçede":0
     VEktör TEmsili : cümle1 :[1,1,0]
'''

#Python ile Bag Of Words

#count vectorizer içeriye akrar
from sklearn.feature_extraction.text import CountVectorizer

#veri seti oluştur
documents=[
    "kedi bahçede",
    "kedi evde"
    ] 

#vectorizer tanımla
vectorizer=CountVectorizer()

#metni sayısal vektörlere çevir
x=vectorizer.fit_transform(documents)

#kelime kümesini oluşturma#sonucları incelenmesi ve vektör temsili
feature_names=vectorizer.get_feature_names_out()

#vektör temsili [bahçede, kedi,evde]
vector_temsili= x.toarray()


print(f"kelime kümesi:{feature_names} ")
print(f"vector_temsili: {vector_temsili}")