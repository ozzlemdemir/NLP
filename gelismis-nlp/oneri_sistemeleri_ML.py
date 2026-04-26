# -*- coding: utf-8 -*-
"""
makine öğrenmesi temelli film öneri sistemi 
"""

#import libs
from suprise import Dataset, KNNBasics, accuracy
from suprise.model_selection import train_test_split

data=Dataset.load_builtin("ml-100k")#kuulanıcı id , film id ve puan


#train test split
trainset,testset=train_test_split(data ,test_size=0.2)

#ML Model crearte : KNN
model_options={
    "name" : "cosine",
    "user_based" :True #kullanıcılar arası benzerlik
    
    }

model= KNNBasics(sim_options=model_options)
model.fit(trainset)

#test
prediction=model.test(testset)
accuracy.rmse(prediction)

#recommandation system
def get_top_n(predictions,n=10):#10 adet öneri yapacak
    top_n={}
    for uid,iid,true_r,est, _ in predictions:
        if not top_n.get(uid):
            top_n[iid]=[]
        top_n[uid].append((iid,est))
    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x:[1], reverse=True)
        top_n[uid]=user_ratings[:n]
        
    return top_n
        
 top_n=get_top_n(prediction,5)
user_id="2"
print(f"top {n} recommandation for user {user_id}")
for item_id, rating in top_n[user_id]:
    print(f"item id : {item_id},score: {rating}")    
        
        
        
        
        
        
        
        
        
        
        
        
        
