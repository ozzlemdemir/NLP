#hidden gizli markov modelleri
"""
hmm her bir durumunun belli bir olasılıkla başka bir duruma geçeceğini ve her durumuun belirli bir gözlemi üreteceğin ivarsayar. 
I kelimesinden sonra yüzde kaç olasılıkla love gelir, you gelir ya da gelmez ve diğer kelimeler için de aynı şekildededir.

"""
"""
part of speech pos :kelimelerin uygun sözcük türünü bulma caslıması 

I(Zamir) am a teacher(isim)

"""
#import libraries

import nltk 
from nltk.tag import hmm
#ornek training data tanımlama

train_data=[
    [("I","PRP"),("am","VBP"),("a","DI"),("tracher","NN")],
    [("You","PRP"),("are","VBP"),("a","DI"),("student","NN")]
    ]

#TRAİN HMM

trainer=hmm.HiddenMarkovModelTrainer()
hmm_tagger= trainer.train(train_data)




#yeni bir cümle oluştur ve cümlenin içerisinde bulunan her bir sözcüğün türünü etiketle
test_sentence ="I am a student".split()
tags=hmm_tagger.tag(test_sentence)
print(f"yeni cümle : {tags}")

"""
yeni cümle :yeni cümle : [('I', 'PRP'), ('am', 'VBP'), ('a', 'DI'), ('student', 'NN')]
cümle 2 : yeni cümle : [('He', 'PRP'), ('is', 'PRP'), ('a', 'PRP'), ('driver', 'PRP')]
"""



