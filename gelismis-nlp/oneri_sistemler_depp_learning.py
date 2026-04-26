# -*- coding: utf-8 -*-
"""
ÖNERİ SİSTEMLERİ 

Kullanıcıların geçmiş davranışlarına ve veriye dayanarak kullanıcı memnutniyetini artırmayı amaçlar

içerik tabanlı öneri sistemleri 
İşbirlikçi Filtreleme : Diğer kullanıcılar benzer özellik gösterir
    kullanıcı temelli işbirlikçi filtreleme
    öğre temelli işbirlikçi filtreleme
    
    
Recomandatiton Sysstem

user(kulalnıcı) :- item(urunler)-ratingler(puanlar)
"""

#importlar
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Embedding,Flatteni, Dense
from tensorflow.keras.optimizers import Adam

from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")

#veri setini oluştur ve problem tanımı 
user_ids = np.array([0,1,2,3,4,0,1,2,3,4])
item_ids = np.array([0,1,2,3,4,1,2,3,4,5])
ratings  = np.array([5,4,3,2,1,5,4,3,2,1])

#train test split
train_test_split(user_ids, item_ids, ratings,test_size=0.2,random_state=42)
user_ids_train, uder_ids_test,item_ids_train,item_ids_test,rating_train, rating_testv=train_test_split(user_ids, item_ids, ratings)


#noral network mimarisi oluşturma
def create_model(num_users,num_items,embedding_dim):
    
    #input katmanı
    user_input=Input(shape=(1,),name="user")
    item_input=Input(shape=(1,),name="item")
    
    #embedding katmanı 
    user_embedding = Embedding(input_dim=num_users, output_dim=embedding_dim,name="users_embedding")#embedding: metinlerin metin temsilinin,sayısallaştırmanın yapıldıgı katman
    item_embedding= Embedding(input_dim=num_users, output_dim=embedding_dim,name="item_embedding")
    
    #vektörleri düzelştir
    user_vecs=Flatten()
    item_vecs=Flatten()
    
    dot_product=Dot(axes=1)([user_vecs, item_vecs])
    output=Dense(1)
    
    model=Model(iputs=[user_input,item_input],outputs=output)
    model.compile(optimizers=Adam(learning_rate=0.001),loss="mean_squared_error")
    
    return model
#mdoel train and test

num_users=5
num_items=6
embedding_dim=8
model=create_model(num_users, num_items, embedding_dim)
model.fit([user_ids_train,item_ids_train],rating_train,epochs=10, validation_split=0.1)


#test

loss=model.evaluate([user_ids_test,item_ids_test],ratings_test)
print(f"test: {loss}")

user_id=np.array([0])
item_id=np.array([5])

prediction= model.predict(user_id,item_id)
print(f"Predicted ratiing for user: {user_id[0]},item: {item_id[0]},{prediction[0][0]:.2f}")









































