import nltk
from nltk.corpus import stopwords

nltk.download("stopwords")#farklı dillerde en cok kullanılan stop words içeren veri seti


#ing stop word analizi (nltk)
stop_word_eng=set(stopwords.words("english"))
text="There are some expamle of handling stop words from some texts."
text_list=text.split()
filtered_words=[word for word in text_list if word.lower() not in stop_word_eng ]
#turkce stop word analizi(nltk)

stop_word_tr=set(stopwords.words("turkish"))
text_tr="Merhaba arkadaşlar çok güzel bir ders işliyoruz. Faydali mı?" #buradaki mı? filterelnmişte gözükür veri ön işemenin önemi!!!
text_list_tr=text_tr.split()
filtered_words_tr=[word for word in text_list_tr if word.lower() not in stop_word_tr]
#kutuphanesiz stop word analizi

#stop word listesi oluştur
tr_stopwords=["için","bu","ile","mu","özel"]
#örnek metin tr
metin="bu bir denemedir bu metinde bulunan özel karakterleri elemek mi acaba"
filtrelenmis= [word for word in metin.split() if word.lower() not in tr_stopwords]
filtrelenmemis= set([word for word in metin.split() if word.lower()  in tr_stopwords])