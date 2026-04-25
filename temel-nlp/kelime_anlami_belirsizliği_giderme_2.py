""""
"""
from pywsd.lesk import simple_lesk, adapted_lesk, cosine_lesk
sentences= [
    
    "I go to the bank deposit money"
    "The river bank was flooded after the heavy rain"
    ]
word="bank"
for s in sentences:
    print(f"sentence :{s}")
    sense_simple_lesk=simple_lesk(s,word)
    print(f"Sense simple: {sense_simple_lesk.definitaion()}")

    sense_adapted_lesk=simple_lesk(s,word)
    print(f"Sense simple: {sense_adapted_lesk.definitaion()}")

    sense_cosine_lesk=simple_lesk(s,word)
    print(f"Sense simple: {sense_cosine_lesk.definitaion()}")
