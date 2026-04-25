"""
metin üretimi ügpt-2 ile 
gpt - llama farklılıkları
"""

#importlar
from tranformers import GPT2LMHeadModel, GPT2Tokenizer
from transformers import AutoTokenizer, AutoModelForCasualLM #llma için

#modelin tanımlanması
model_name= "gpt2"
model_name="huggyllama/llama-7b" #•llama

#tokenization ve model olusturma
tokenizer=GPT2Tokenizer.from_pretrained(model_name)
tokenizer_llama=AutoTokenizer.from_pretrained(model_name) #llama


model=GPT2LMHeadModel.from_pretrained(model_name)
model=AutoTokenizer.from_pretrained(model_name)#llama

#modeli kullanarak encoder geliştirme /metin rüetimi gerçekleştirme
text="I go to school for"


#tokenization
inputs= tokenizer.encode(text, return_tensors="pt")#sayılara çevirecek metni /inputs 
inputs_llama=tokenizer_llama(text, return_tensors="pt")
#metin üretimini gerçekleştirelim

outputs =model.generate(inputs,max_lenght=55)#inputs -> modelin baslangıc noktası, max_lenght max token(sözcük) sayısı
outputs_llama=outputs =model.generate(inputs,max_lenght=55)



#modelin ürettiği tokenleri okunabilir hale getirmemiz lazım
generated_text=tokenizer.decode(outputs[0],skip_special_tokens=True) #özel tokenleri metinden çıakr . Ör; başlangıç ve bitiş tokenleri cümlenin. EOF, EOS
generated_text_llama=tokenizer_llama.decode(outputs[0],skip_special_tokens=True) 
#üretilen metni print ettirelim
print(generated_text)



#!!!!!!!!!! GPT2 600 MB LIK ALAN İSTEYCEK VE YÜKLENMESİ YAKLAŞIK 10 DK SÜRECEK