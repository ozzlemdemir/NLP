#word embedding : kelimeleri sayisal vektörlere ifaede eden yöntemdir.
"""
keliemleri arasısındaki anlamsal ilişkileri öğrenmeyi sağlar. 
neden vektör ? -> Dilsel anlamı yakalamak için 
matematiksel işlemler : kelimeler arası ilişkileri bulma
verimli temsil için de vektörlerle kullanılır



Word2Vec NEdir ?
    anlamsal matematiksel işlemlerle anlamsal yakıınlıkları kelime komşuluklarına göre öğrenir
    Google ve Tomas Mikolov ekibi tarafından geliştirilmiş 
    Veri seti olarak :Google News corpus yaklaşık 100 milyar kelime. Siyaset ekonomi teknoloji alanında...,
    Temelde CBOW(Continuous Bag of Words) ve Skip Gram
    CBOW : VErilmeyen kelimeyi tahmin etme skip-gram ise tam tersi
    
FastText?
    Meta tarafından geliştirildi. Kelimeleri karakter seviyesinde de öğrenir . nadir kelimeler için güçlü bir modeldir.
    wikipedia, Common Crawl gibi büyütk veri setleri

VEktör uzayı ve anlam yakınlığı nedir?
    Kelimelerin vektör uzayında anlamlarına göre uzayda uzak veya yakın olur. 
    Yakınlık ve uzaklık ayrımı kosinus benzerliği ile yapılabilir.
    açıya göre (-1 - 1 arasında) . değere göre yakın veya uzaklık anlamları çıkartılır.
    
    
Benzerlerin Görselleştirilmesi :
        t-SNE, PCA
        
        
RECURRENT NEURAL NETWORKS (RNN)
-zAzman serisi ve Sekans Verisi
-Standart Sinir Ağları ZAman serilerinden Neden yetersiz
-Rnn nedir ve mimarisi nedir nasıl çalışır?
-Vanishing Gradient Problemi


ZAman serisi NEdir? 
    ardışık veriler, finans ,iklim,sensör...
    sekans veriler , sirali : doğal dil, DNA

Dil ve Zaman Serisi verilerinde Dizisel Bağımlılık NEdir?
    Dizisel Bağımlılık : Zman serisi ve dil verilerinde ,her bir öğre kelime veya veri noktası sırasıyla önceki öğelere bağımlıdır.
    Doğal Dil Örneği : Cümlede bir kelimenin anlamı , önceki kelimelerle ilişkili olabilir. Örneğin ben kahve içiyorum kelimesinin anlamı önceki kelimelerden etkilenir.
    Zaman serisi örneği : Hava sıcaklığının yarın ne olacağı, bugünkü ve önceki günlerin sıcaklığına bağlı olabilir.
    

    RNN
STandar Sinir Ağları NEden yetersiz?
    sabit girdi çıktı ,zaman bağımlılığı, geçmiş bilgiyi kaybetme.
    RNN ler sekans verileri işlemek için özel tasarlanmıştır.
        önceki zaman adımındaki bilgiyi saklayarak sonraki adımlara iletir. Bağlamı anlamada daha iyi .
        
    RNN Mimarisi nasıl çalışır?
        Her Zaman adımında bir gizli katman , hidden layer bulunur. Önceki bilgileri taşır
        Zaman boyutunda tekrar yapısı.
        
        
Vanishing Gradient Sorunu?
    -RNN lerde ortaya çıkan backprob sırasında gradyanlar çok küçük hale gelir güncellenemez ; öğrenemez, 
    DErin ağlarda türevler küçülür ve sıfıra yaklaşır.

RNN lerle dil modelleme yapılabilir, makine çevirisi translete yapılabilir, duygu analizi yapılabilir, konuşma tanıma yapılabilir, metin üretimi yapılabilir.

"""

