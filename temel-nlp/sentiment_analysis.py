# -*- coding: utf-8 -*-
"""
duygu analizi 
    müşteri geri bildirimi
    sosyal medya analizi 
    pazarlama stratejisi
    
    
PROBLEM TANIMI VE VERİ SETİ 
veri seti :amazon yorumları (pozitif mi negatif mi 0 ya da 1 )
amazon veri seti içerisinde bulunan yorumların neatif mi pozitif mi oldugunnu sınıflandırma : binary classification


"""
#import libraries
import pandas as pd 
import nltk

from nltk.sentiment.vader import SentimentIntensityAnalyzer#☺duygu analizi gerçekleştirecek model
from nltk.corpus import stopwords 
from nltk.tokenize import WordPunctTokenizer
from nltk.stem import WordNetLemmatizer

nltk.download("vader_lexicon") #duygu analizi için gerekli veriyi indirme
nltk.download("stopwords")
nltk.download("punkt")
nltk.download("wordnet")
nltk.downlaod("omw-1.4")

#veri seti yükleme

df=pd.read_csv("amazon.csv") #20 bin satır. 2 sütüun(0 mı 1 mi ,yorum)

lemmatizer=WordNetLemmatizer()
#text cleanin ve preproecessing
def clean_preprocess_data(text):
    #☻tokenize
    tokens=Wordtokenize_tokenize(text.lower())
    #stopwords
    filtered_tokens=[token for token in tokens if token not in stopwords.words("english")]
    
    #lemmaları bulma
    lemmatized_tokens=[lemmatizer.lemmatize(token) for token in filtered_tokens]
    #birleştirme join
    processed_text =" ".join(lemmatized_tokens)
    
    return processed_text
df["reviewText2"]=df["reviewText"].apply(clean_preprocess_data)
#sentiment analysis (nltk kutuphanesi ile)
analyzer=SentimentIntensityAnalyzer()

def get_sentiments(text):
    
    score=analyzer.polarity_scores(text)
    sentiment=1 if score["pos"] >0 else 0
    
    return sentiment


df["sentiment"]=df["reviewText2"].apply(get_sentiments)

#evualitaion - test
from sklearn.metrics import confusion_matrix, classification_report
cm=confusion_matrix(df["Positive"], df["sentiment"])

print(f"Confusion matrix : {cm}")




















