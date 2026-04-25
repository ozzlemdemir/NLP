"""
long-short- term memory(LSTM)

RNN 'nin bir türüdür. Amacı zaman bağımlı verilerde uzun dönem bağımlılıkları öğrenmektir.
VAnishing gradient problemini çözmeyi amaçlar. uzun vadeli bağımlıkları öğrenme.

hücreler ve kapılar ile hangi bilgiin unutlacağı hangisinin kalacağı gibi bilgileri belirler
lstm bileşenleri
    hücre durumu ,
    giriş kapısı : yeni gelen bilginin ne kadarının aktarılacağını belirler
    unutma kapısı : geçmişten gelen verinin ne kadar aktarılcağını belirler
    çıkış kapısı
lstm işleyişi :
    unutma kapısı
    giriş kapısı
    hücre durmunun güncellenmesi
    çıkış kapısı
    

"""

"""
metin üretimi 
lstm train with data
text data = gpt ile oluştur
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

#eğitim verisi 
texts=[
]

#metin temizleme ve preprocessing : tokenization, padding, label encoding

#tokenization
tokenizer= Tokenizer()
tokenizer.fit_on_texts(texts)#metinler üzerindeki kelime frekanslarını öğren
total_words=len(tokenizer.word_index)+1

#☺n-gram dizileri oluştur ve padding uygula
input_sequences=[]
for text in texts:
    #metinleri kelime indexlerine çevir
    token_list=tokenizer.text_to_sequences([text])[0]
    for i in range(1, len(token_list)):
        n_gram_sequence=token_list[:i+1]
        input_sequences.append(n_gram_sequence)
        
#en uzun diziyi bulalım, tüm dizileri aynı uzunluğa getirelim
max_sequence_lenght=max(len(x) for x in input_sequences)

#dizilere padding işlemi uygula , hepsinin ayni uzunlukta olmasını sağla
input_sequences=pad_sequences(input_sequences, maxlen=max_sequence_lenght,padding="pre")

#x(girdi), y(hedef değişken)
X=input_sequences[:,:-1]
Y=input_sequences[:,-1]

#LSTM modeli oluştur, compile, train ve evaluate
model= Sequential()

#embedding 
model.add(Embedding(total_words,50, input_lenght=X.shape[1]))

#lstm
model.add(LSTM(100, return_sequences=False))

#output
model.add(Dense(total_words,activation="softmax"))

#model compile
model.compile(optimizer="adam", loss="categorical_crossentropy",metrics=["accuracy"])
model.fit(X,Y, epochs=100, verbose=1)


#model prediction
def generate_text(seed_text,next_words):
    for _ in range(next_words):
        #girdi metnini sayisal verilere dönüştür
        token_list=tokenizer.texts_to_sequences([seed_text])[0]
        #padding
        token_list=pad_sequences([token_list],maxlen=max_sequence_lenght-1,oadding="pre")
        #prediction
        predicted_probabilities=model.predict(token_list,verbose=0)
        #en yuksek olasılığa sahip kelimenin indexini bul
        predicted_word_index=np.argmax(predicted_probabilities,axis=-1)
        #tokenizer ile kelime indexinden asil kelimeyi bul
        predicted_word=tokenizer.index_word[predicted_word_index[0]]
        #tahmin edilen kelimeyi seed_text e ekle
        seed_text =seed_text+ " "+predicted_word
    return seed_text

seed_text= "sinemaya gitmek"
print(generate_text(seed_text, 6))





































