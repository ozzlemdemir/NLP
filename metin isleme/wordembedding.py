#word embedding 
'''
kelimeleri sayısal vektörlerre çevirr. bu temsiller kelimeler arasındaki anlamsal ve dilbigisel ilişkikeri yakalamayı hedefler
koordinatta mesafesel olarak birbirine yakın mesafede bulununan kelimeler anlamsal benzerlik çıakrtılabilir.
örneğin king ve queen kelimeleri benzerdir
 matematiksel oalrak :
        "king"-"man"+"woman"="queen"
        
word embedding modelleri:
    word2vec,GloVe,FastText.
    
'''
#python ile kodlama


#import libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA #principle component analycis. boyut küçültme

from gensim.models import Word2Vec
from gensim.utils import simple_preprocess

#örnek veri seti oluştur
sentences=[
    "köpek çok tatlı bir hayvandır",
    "kediler genellikle bağımsızdır",
    "köpekler sadık ve dost canlısıdır",
    "köpekler evcil hayvanlardır",
    "hayvanlar isnanlar için iyi arkadaşlardır"
    ]
tokenized_sentences = [simple_preprocess(sentence) for sentence in sentences]

#modelleri oluştur 
word_to_vec_model=Word2Vec(sentences=tokenized_sentences, vector_size==50,windows=5,min_count=1,sg=0)

#word2vector


#fasttext



#görselleştirme PCA



