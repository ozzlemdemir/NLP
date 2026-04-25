#MAximum Entropy modelleri : duygu analizi problemlerinde(sınıflandırmada) esneklik 
"""
duygu analizi : olumlu veya olumsuz olarak sınıflandırcağız

"""
#import libraries
from nltk.classify import MaxentClassifier
#veri seti tanımlama
train_data=[
    ({"love":True,"amazing":True,"happy":True,"terrible":False},"positive"),
    ({"great": True, "excellent": True, "bad": False, "poor": False}, "positive"),
    ({"sad": True, "boring": True, "good": False, "worst": True}, "negative"),
    ({"disappointing": True, "awful": True, "slow": True, "useful": False}, "negative"),
    
    ]

#train maxiumum entropy classifeier

classifier = MaxentClassifier.train(train_data, max_iter=10)
#yeni cumle ile test
test_sentence= "bad think about it "
all_words = set(word for features, label in train_data for word in features)
features= {word: (word in test_sentence.lower().split()) for word in all_words}


label= classifier.classify(features)
print(f"spnuc :{label}")