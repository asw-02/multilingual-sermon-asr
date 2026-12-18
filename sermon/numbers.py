"""Conservative spoken-number normalization for Bible reference candidates."""
import re

GERMAN = "null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf dreizehn vierzehn fünfzehn sechzehn siebzehn achtzehn neunzehn".split()
NUMBERS = {s:i for i,s in enumerate(GERMAN)}
for i,ten in enumerate("zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig".split(),2):
    NUMBERS[ten]=10*i
    for j in range(1,10):
        NUMBERS[("ein" if j==1 else GERMAN[j])+"und"+ten]=10*i+j

for names in ("ஒன்று இரண்டு மூன்று நான்கு ஐந்து ஆறு ஏழு எட்டு ஒன்பது பத்து பதினொன்று பன்னிரண்டு பதின்மூன்று பதினான்கு பதினைந்து பதினாறு பதினேழு பதினெட்டு பத்தொன்பது",
              "முதலாம் இரண்டாம் மூன்றாம் நான்காம் ஐந்தாம் ஆறாம் ஏழாம் எட்டாம் ஒன்பதாம் பத்தாம் பதினொன்றாம் பன்னிரண்டாம் பதின்மூன்றாம் பதினான்காம் பதினைந்தாம் பதினாறாம் பதினேழாம் பதினெட்டாம் பத்தொன்பதாம்"):
    NUMBERS.update({s:i for i,s in enumerate(names.split(),1)})
NUMBERS.update({"பதினாலு":14,"பத்தை":10,"நாலு":4})
for i,stem in enumerate("இருப முப்ப நாற்ப ஐம்ப அறுப எழுப எண்ப தொண்ணூ".split(),2):
    for j,end in enumerate("து த்தொன்று த்திரண்டு த்துமூன்று த்துநான்கு த்தைந்து த்தாறு த்தேழு த்தெட்டு த்தொன்பது".split()):
        NUMBERS[stem+end]=10*i+j
    for j,end in enumerate("தாம் த்தொன்றாம் த்திரண்டாம் த்துமூன்றாம் த்துநான்காம் த்தைந்தாம் த்தாறாம் த்தேழாம் த்தெட்டாம் த்தொன்பதாம்".split()):
        NUMBERS[stem+end]=10*i+j
    for j,end in enumerate(("ஒரு","ரண்டு","மூன்று","நான்கு","ஐந்து","ஆறு","ஏழு","எட்டு","ஒன்பது"),1):
        NUMBERS[stem+"த்தி"+end]=10*i+j
    NUMBERS[stem+"த்தொரு"]=10*i+1
    NUMBERS[stem+"த்திஒன்றை"]=10*i+1
    NUMBERS[stem+"த்திமூன்றாம்"]=10*i+3
    NUMBERS[stem+"த்திநான்கு"]=10*i+4

# Compound numbers commonly used when reading Psalms aloud.
GERMAN_REMAINDERS = {name:value for name,value in NUMBERS.items()
                     if name[0].isascii() and 0<value<100}
for prefix in ("hundert","einhundert"):
    NUMBERS[prefix]=100
    NUMBERS.update({prefix+name:100+value for name,value in GERMAN_REMAINDERS.items()})
NUMBERS.update({word:n for n,word in enumerate(
    "முதலாவது இரண்டாவது மூன்றாவது நான்காவது ஐந்தாவது ஆறாவது ஏழாவது எட்டாவது ஒன்பதாவது பத்தாவது பதினொன்றாவது பன்னிரண்டாவது பதின்மூன்றாவது பதினான்காவது பதினைந்தாவது பதினாறாவது பதினேழாவது பதினெட்டாவது பத்தொன்பதாவது".split(),1)})
NUMBERS.update({"பதிமூன்றாம்":13, "பதிமூன்றாவது":13, "ஆறுாவது":6})


def numeric(text):
    text = re.sub(r"(?i)\b((?:ein)?hundert) +([a-zäöüß]+)\b",
                  lambda m:m[1]+m[2] if m[2].lower() in GERMAN_REMAINDERS else m[0],text)
    text = re.sub(r"வசனத்திலிருந்து\s+", "bis ",text)
    # ASR may separate all three parts of a Tamil ordinal.
    def compound(m):
        unit=NUMBERS.get(m[3])
        if not unit or unit>9:
            return m[0]
        tens=NUMBERS[m[2]+"து"]
        return str((100 if m[1] else 0)+tens+unit)
    text = re.sub(r"(?:(நூற்று|நூற்ற|நூற்றில்)\s+)?(இருப|முப்ப|நாற்ப|ஐம்ப|அறுப|எழுப|எண்ப)த்தி?\s+([஀-௿]+)",
                  compound,text)

    # Split Tamil tens followed by a separately transcribed ordinal or unit.
    text = re.sub(r"(இருப|முப்ப|நாற்ப|ஐம்ப|அறுப|எழுப|எண்ப)த்த\s+இரண்",r"\1த்திரண்",text)
    text = re.sub(r"த்தி\s+","த்தி",text.lower()).replace("த்திரரண்","த்திரண்")
    text = text.replace("த்திொன்று","த்தொன்று")
    return re.sub(r"[a-zäöüß஀-௿]+",lambda m:str(NUMBERS.get(m[0],m[0])),text)


def spoken(text,aliases):
    text = numeric(text)
    for name in sorted(aliases,key=len,reverse=True):
        if name not in text or len(name)<3:
            continue
        pattern = (r"(?<![\w஀-௿])"+re.escape(name)+
                   r"[, ]+(?:kapitel )?(\d{1,3})(?: அதிகார[ம்ைத]+)?"
                   r"((?:[, :]+(?:(?:vers[e]?|bis|und) )?\d{1,3}){0,8})")
        for m in re.finditer(pattern,text):
            values = m[2]
            if text[m.end():].startswith(" அதிகார"):
                # The speaker may repeat the chapter after the verse number.
                values=re.sub(r"[, ]+"+re.escape(m[1])+r"$","",values)
            nums = [int(x) for x in re.findall(r"\d+",values)]
            if not nums and "அதிகார" not in m[0] and "kapitel" not in m[0]:
                continue
            if len(nums)>1 and ("bis" in m[2] or nums==list(range(nums[0],nums[-1]+1))):
                yield aliases[name],int(m[1]),nums[0],nums[-1]
            else:
                for v in nums or [None]:
                    yield aliases[name],int(m[1]),v,None
            return
