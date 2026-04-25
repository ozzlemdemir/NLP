#metinlerdeki fazla boşlukları ortadan kaldırma

text0="Hello    world!   2035"
text0.split() #Out[3]: ['Hello', 'world!', '2035']
clean_text0= " ".join(text0.split())
print(f"text orj: {text0} \n cleaned_text: {clean_text0}")

#büyük-> küçük harf çevirme 

text1= "Hello, World! 2035"
clean_text1=text1.lower() #kücük harfe çevirecek

#noktalama işaretlerini kaldırma

import string 

text3="Hello, World! 2035"
clean_text3=text3.translate(str.maketrans("","",string.punctuation))
print(f"clean_text3: {clean_text3}")

#özel karakterleri kaldırma

import re 
text4="Hello, World! 2035%"
clean_text4= re.sub(r"[^A-Za-z0-9\s]","",text4)
print(f"temiz : {clean_text4}")

#yazım hatalarını düzelt
'''
from textblob import TextBlob #metin analizlerinde kullanılan kutuphane
text5="Hello, Wirld! 2035"
clean5=TextBlob(text5).correct() #yazım hatalarını duzeltir
print(f"temiz5: {clean5}")
'''

#html ve url etiketlerini kaldır


from bs4 import BeautifulSoup
text6="<div>Hello World! 2035</div>"
#beatufil soup ile html yapısını pars et get_text ile text kısmın ıçek 
clean6=BeautifulSoup(text6, "html.parser").get_text()
print(f"temizzzz :{clean6}")

