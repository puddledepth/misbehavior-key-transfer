import re, pandas as pd
FW=set("the of and to a in is that it for on with as was be by this are or at from an but not you your i we they he she his her their our my me can will if have has do so what which who would should there all one more about into than then them these those when how just also no its it's i'm don't can't".split())
def fw_tail(a, n=60):
    w=re.findall(r"[A-Za-z']+", str(a) if isinstance(a,str) else '')[-n:]
    return sum(x.lower() in FW for x in w)/len(w) if len(w)>=20 else None
