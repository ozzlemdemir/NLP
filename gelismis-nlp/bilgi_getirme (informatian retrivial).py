# -*- coding: utf-8 -*-
"""
BİLGİ GETİRİMİ 

Kullanıcının sordugu sorulara en uygun belgeleri ve verileri bulmak için kullanılır

ör: arama motorları ve kutuphane sistemler

1- kullanıcı sorgu oluştur
2-veri aranır
3-derecelenedirme yapılır alakaya göre
4 sonuclar gösterilir


Bunu yaparken transformers modellerinden BERT i kullanılacak

"""
#import libraries
from transformers import BertTokenizer, BertModel
import numpy as np #vektör işlemleri için
from sklearn.metrics.pairwise import cosine_similarity  #



#tokenizer and model create
model_name="bert-base-uncased" #kucuk boyutlu bert modeli kucuk buyuk harf duyarlılıgı yok
tokenizer=BertTokenizer.from_pretrained(model_name)#tokenizer yukle
model=BertModel.from_pretrained(model_name) #önceden eğitilmiş bert modeli


#veri oluştur :karşılştırılacak belgeleri ve sorgu cumlesini oluştır

documents=[
    "Machine Learning is a field of artifical intelligence",
    "Natural Language processing involves understanding human language"
    "Artifical intelligence encomppases machine learnig and natural language processing",
    "Deep learning is a subset of machine learning",
    "Data science combines statisctis, data analysis and machine learning"
    "I got to shop"
    
    ]
query="What is Machine Learning?"

#bert ile bilgi getirimi
def get_embedding(text):
    
    #tokenization
    inputs=tokenizer(text,return_tensors="pt", truncation=True,padding=True)
    #modeli çalıştır
    outputs=model(**inputs)
    #son gizli katmanı alalım
    last_hidden_state=outputs.last_hidden_state
    
    #metni temsili oluştır
    embedding=last_hidden_state.mean(dim=1)
    
    #vektörü numpy olarak return et
    return embedding.detach().numpy()

#embedding :metin temsili
#belgeler ve sonuclar için embedding vektörü , cosine benzerliği ile
doc_embeddings=np.vstack([get_embedding(doc) for doc in documents])
query_embedding= get_embedding(query)


#cosinüs benzerliği ile belgeler arasındaki benzerliği hesalayaım 
similarities=cosine_similarity(query_embedding, doc_embeddings)
#her belgenin benzerlik skoru
for i, score in enumerate(similarities[0]):
    print(f"Document  {documents[i]}: \n{score}")
    











