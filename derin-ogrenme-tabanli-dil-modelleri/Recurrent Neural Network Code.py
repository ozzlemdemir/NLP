
"""
Solve classifiaction problem with RNN Sentiment Analysis with NLP Deep Learning Based Language Model
duygu analizi -> olumlu- olumsuz cümlelerin etiketlenmesi , sınıflandırmaa
restoranlarla ilgili müşterilerin yorumlarından değerlendirme
"""
#import lbiraries

import numpy as np 
import pandas as pd

from gensim.models import Word2Vec #metin temsili

from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Embedding
from tensorflow.keras.preprocessing.text import Tokenizer

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
#veri seti oluşturma

data = {
    "text": [
        # --- Pozitif Yorumlar (50 Adet) ---
        "Yemeklerin lezzeti harikaydı, herkese tavsiye ederim.", "Servis çok hızlıydı, garsonlar çok ilgiliydi.",
        "Mekanın atmosferi büyüleyici, çok nezih bir yer.", "Hayatımda yediğim en iyi pizzaydı.",
        "Fiyat performans açısından bölgedeki en iyi restoran.", "Temizlik konusunda çok titizler, içim rahat yemek yedim.",
        "Sunumlar görsel bir şölen gibiydi, bayıldım.", "Çocuk oyun alanı olması aileler için büyük avantaj.",
        "Mezeler taptaze ve çok çeşitliydi.", "Vegan seçeneklerinin olması beni çok mutlu etti.",
        "Müzik seçimi çok yerindeydi, baş ağrıtmıyor.", "Tatlılar efsane, özellikle cheesecake denemelisiniz.",
        "Rezervasyon sürecinde çok yardımcı oldular.", "Porsiyonlar oldukça doyurucu ve malzemeler kaliteli.",
        "Garsonların güler yüzü bile gitmek için bir sebep.", "Bahçesi çok keyifli, yaz akşamları için ideal.",
        "Çorbalar tam kıvamında ve sıcacık geldi.", "İkramlar için çok teşekkür ederiz, çok nazikler.",
        "Deniz ürünleri çok taze ve iyi pişmişti.", "Lokasyon olarak çok merkezi ve ulaşımı kolay.",
        "Kutlama yapmak için mükemmel bir tercih.", "Menü çok zengin, her damak tadına uygun bir şey var.",
        "Kahvaltısı çok zengin ve ürünler organik.", "Hizmet kalitesi standartların çok üzerinde.",
        "Sıcak ve samimi bir aile işletmesi.", "Etler tam istediğim derecede pişmişti.",
        "Lavabolar bile tertemizdi, hijyene önem veriliyor.", "Kendi yapımları olan limonata harika.",
        "Hafta sonu gitmemize rağmen servis aksamadı.", "Modern ve şık bir dekorasyonu var.",
        "Çalışanlar işini profesyonelce yapıyor.", "Fiyatlar bu kaliteye göre oldukça makul.",
        "Sürekli gittiğimiz ve hiç pişman olmadığımız bir yer.", "Otopark sorunu olmaması büyük kolaylık.",
        "Yemekten sonra içtiğimiz çay taze ve güzeldi.", "Mutfak ekibini tebrik ederim, ellerine sağlık.",
        "Huzurlu bir akşam yemeği için doğru adres.", "Işıklandırma çok kararında, göz yormuyor.",
        "Geleneksel lezzetleri modern dokunuşlarla sunuyorlar.", "Hızlı bir öğle yemeği için en iyi durak.",
        "Sandviçleri çok doyurucu ve farklı.", "Sosları kendilerinin yapması büyük fark yaratıyor.",
        "Müşteri memnuniyetine gerçekten değer veriyorlar.", "Her şey kusursuzdu, on üzerinden on.",
        "Dondurmalı irmik helvası denemeden çıkmayın.", "Ev yapımı mantıları muazzam.",
        "İçecekler tam zamanında ve soğuk geldi.", "Menüdeki fotoğraflarla gelen yemekler aynı.",
        "Samimiyet ve lezzet bir arada.", "Yine geleceğiz, her şey için teşekkürler.",

        # --- Negatif Yorumlar (50 Adet) ---
        "Yemekler buz gibi geldi, hiç memnun kalmadık.", "Garsonlar çok kaba ve ilgisiz davranıyorlar.",
        "Siparişimiz tam bir buçuk saatte ancak geldi.", "Fiyatlar gereksiz pahalı, porsiyonlar çok küçük.",
        "Masa örtüleri kirliydi ve yerler yapış yapıştı.", "Yemekten sonra mide ağrısı çektik, hijyen sıfır.",
        "Müzik sesi o kadar yüksek ki konuşamıyoruz.", "Rezervasyonumuz olmasına rağmen yarım saat bekletildik.",
        "Ana yemek gelmeden içecekler bitti, servis çok düzensiz.", "Etler ayakkabı tabanı gibi sert ve lezzetsizdi.",
        "Menüdeki çoğu ürün o gün yoktu, seçenek çok az.", "Çorbada saç çıktı, iğrenç bir deneyimdi.",
        "Klimalar çalışmıyordu, içerisi çok sıcaktı.", "Garsonlar sürekli bahşiş bekliyor gibi davranıyor.",
        "Tatlı bayattı ve kokuyordu.", "Verilen paraya kesinlikle değmez.",
        "Yan masadakiler çok gürültülüydü, kimse müdahale etmedi.", "Salata hiç yıkanmamış gibi kum doluydu.",
        "Yanlış sipariş getirdiler ve değiştirmemek için direndiler.", "Bardaklar lekeli ve tabaklar çatlaktı.",
        "İnternetteki yorumlara aldanıp geldik ama hayal kırıklığı.", "Çocuk odası çok bakımsız ve kirliydi.",
        "Hesapta içmediğimiz içecekler vardı, dikkat edin.", "Ekmekler bayat ve sertti.",
        "Tuzluklar boştu, peçete bile istemek zorunda kaldık.", "Kendi sitelerindeki fiyatlarla menü farklı.",
        "Mekan çok havasız ve dar, daraldık.", "Garsonlar siparişi alırken bizi dövecek gibiydi.",
        "Makarna haşlanmamış, diri kalmıştı.", "Tuvaletler çok kötü kokuyordu.",
        "Soslar çok ağır ve mide yakıyor.", "Paket servis kutusu parçalanmış halde geldi.",
        "İçecekler sıcak, yemekler soğuktu; tam tersi olması gerekirdi.", "Müşteriye saygı duyulmayan bir yer.",
        "Kapıdaki karşılama çok kaba ve iticiydi.", "Bölgedeki en kötü deneyimimizdi.",
        "Pizza hamuru çiğ kalmıştı.", "Kızartmalar çok yağlı ve ağır kokuyordu.",
        "Masalar birbirine çok yakın, mahremiyet yok.", "Çatal bıçaklar yağ içindeydi.",
        "Servis elemanları çok acemi, her şeyi döküyorlar.", "Menü çok karışık ve anlaşılmaz.",
        "Bir daha önünden bile geçmem.", "Yemekler çok tuzluydu, yenmeyecek haldeydi.",
        "Sipariş ettiğimiz şarap yerine başka bir şey getirdiler.", "Dışarıdaki masalar egzoz dumanı altında.",
        "Mutfaktan sürekli bağırma sesleri geliyor, huzur yok.", "Ispanaklı börekte hiç ıspanak yoktu.",
        "Şikayetimizi ilettik ama kimse özür bile dilemedi.", "Vaktinizi ve paranızı burada harcamayın."
    ],
    "label": ["positive"] * 50 + ["negative"] * 50
}

#metin temizlemeve preporcessing: tokenizastion, padding, label encoding, train test split

#tokenizitaion 
tokenizer= Tokenizer()
tokenizer.fit_on_

#metin temisli : word embedding : word2vec



#modelling : build, train ve test rnn modeli