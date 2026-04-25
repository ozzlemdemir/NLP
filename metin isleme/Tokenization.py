#tokenizasyon
#metni kücük parçalara ayırmaktır. "We Love NLP!" de ki WE , Love , NLP ve ! birer tokendir.
#bunu nedne yapıyoruz? işlemleri kolaylaştırmak için. Yönetilebilrik ve analiz için. 
#Python ile imlementasyonu : 
    
import nltk #nature language tool kit
nltk.download("punkt")#metni kelime ve cümle bazından tokenlara ayırabilmek için gerekli 
text="Hello, World!! How Are You? Hello, hi ..."
#kelime tokenizasyonu : word_tokenize: metni kelimelere ayırır, bu işlemden sonra noktalama işaretleri ve boşluklar ayrı birer token oalrak elde edilecektir.
word_tokens= nltk.word_tokenize(text)
#gereksiz karakterler çıakrılır işaretler vb.

#cümle tokenizasyonu: sent_tokenize: metni cümlelere ayrırı , her bir cümle birer token olur
sentence_tokens=nltk.sent_tokenize(text)


#stemming :kök bulma , kelimenin eklerini çıkararak köklerini bulma işlemidir. koşuyor-> koş
#lemmatization: kelimeleri sözlükteki temel formlara lemma dönüştürme işlemidir.

nltk.download("wordnet") #lemmatization için gerekli veri tabanı
from nltk.stem import PorterStemmer #stemming işlmei için
#porter stemmer nesnesini olutşur: 
stemmer=PorterStemmer()
words=["running", "runner", "ran","runs","better","go","went"]

#kelimelerin stemlerini(köklerini) buluyoruz stem( ) fonk ile
stems=[stemmer.stem(w) for w in words]
print(f"stemler: {stems}")

#lemmatization,
from nltk.stem import WordNetLemmatizer

lemmetizer=WordNetLemmatizer()
words1=["running", "runner", "ran","runs","better","go","went"]
lemmas= [lemmetizer.lemmatize(w,pos='v')for w in words1] #v -> verb yani fiil olarak işle demek
print(f"lemmeler: {lemmas}")

#durdurma kelimeleri -stop words (ön işlemede metinten çıakrtılır)
#metinlerde anlamı az olan kelimelerin analizi ve de ile mi çok gibi ---- and the is to of it that
