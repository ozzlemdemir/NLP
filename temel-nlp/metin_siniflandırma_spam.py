"""
spam veri seti -> spam ve ham-> binary classificatiın with Decision tree

"""

#importlar
import pandas as pd


#veri seti yükleme
data=pd.read_csv("spam.csv",encoding="latin-1")
data.drop(['Unnamed: 2','Unnamed: 3','Unnamed: 4'],axis=1, inplace=True)#istemediğimiz sutunları çıkarır. axis -> sutun bazlı, inplace-> yeni veri setini dataya guncelle
data.columns= ["Label","text"]


#veri ön işleme ve veriyi keşifsel analiz yapma . missing value var mı yok mu 
print(data.isna().sum()) #kayıp veri null olanları bulur ve toplar yazdırır.

#text cleaning and preporcessing (özel karakterler, kücük harf yapma, tokenizationi stop words, lemmatize)
import nltk 
nltk.download("stopwords")#çok kullanılan ve anlam taşımayan kelimeri çıakrır
nltk.download("wordnet")#lemma yani kelime köklerini bulmak için veriseti
nltk.download("omw-1.4")#♫wordnete aşt farklı dillerin kelime anlamalrını içeren veri seti

import re 
from nltk.corpus import stopwords #stopwordlerden kurtulmak için
from nltk.stem import WordNetLemmatizer #lemmatization

text= list(data.text)
lemmatizer=WordNetLemmatizer()

corpus=[] #temiz veri setini tuttuğumuz liste
for i in range(len(text)):
    r=re.sub("[^a-zA-Z]"," ",text[i])   #metindeki harf olmayan tum karakterlerden kurtulduk
    r=r.lower() 
    r=r.split()#kelimelere ayır
    r=[word for word in r if word not in stopwords.words("english")] #anlamsız kelimelerden kurtulma
    r= [lemmatizer.lemmatize(word) for word in r]
    r=" ".join(r)
    
    corpus.append(r)
        
data["text2"]=corpus #text ve text2 yi kRŞILAŞTIR
print(data.columns)

#model training ve evalution
X=data["text2"]
y=data["Label"]#target

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test=train_test_split(X,y, test_size=0.20, random_state=42)

#☻metin temsili yaparak sayılaşştırmamız lazım
#feature extraciton (bag of words)
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer()
X_train_cv=cv.fit_transform(X_train)

#classifier training : model training and evaluation
from sklearn.tree import DecisionTreeClassifier
dt=DecisionTreeClassifier()
dt.fit(X_train_cv, y_train) #eğitim

X_test_cv  = cv.transform(X_test)

prediction=dt.predict(X_test_cv)


#karşılaştırma için confusion matrix
from sklearn.metrics import confusion_matrix
c_matrix=confusion_matrix(y_test, prediction)


accuracy=100*(sum(sum(c_matrix))-c_matrix[1,0],c_matrix[0,1])/sum(sum(c_matrix))

print(f"Basarım : {accuracy}")






