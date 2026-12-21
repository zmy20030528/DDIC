"""One-symbol comparison of Fang v1 Algorithms 9-11 (3G/4G validity only) and DDIC. No integer approximations to p in the examples."""
from fractions import Fraction as F
import json
H=1<<31; Q=H//2; MOD=H*2

def leaf(p,c,v):
    # From the initial full interval and j=w, u=0.
    floor2=lambda x:1<<(int(x).bit_length()-1)
    l,h,j,u=0,MOD-1,32,0
    a,b=floor2(MOD*(1-p)),floor2(MOD*p)
    if c<a: x,h=0,a-1
    elif c>=MOD-b:x,l=1,MOD-b
    else:return 'forbidden'
    while l//H==h//H:
        l,h,j,u=2*l%MOD,(2*h+1)%MOD,j+1,0
    while (h&Q)==0 and (l&Q)!=0:
        l,h,j,u=2*(l-Q),2*(h-Q)+1,j+1,u+1
    return (x,j-32-u,j-32-u==v)

def ddic(p,b,payload):
    # Zero overlap, one decision. p is dyadic. Inclusive high.
    cut=int(MOD*(1-p));l,h=(cut,MOD-1) if b else (0,cut-1)
    c=int.from_bytes((payload+bytes(4))[:4],'big');assert l<=c<=h
    r=s=0;bits=''
    while True:
        if h<H or l>=H:
            a=int(l>=H);bits+=str(a)+str(1-a)*s;s=0;k=a*H
        elif l>=Q and h<3*Q:k=Q;s+=1
        else:break
        l,h,c=2*(l-k),2*(h-k)+1,2*(c-k);r+=1
    a=int(l>=Q);bits+=str(a)+str(1-a)*(s+1);raw=int(bits.ljust(8,'0'),2).to_bytes(1,'big');L=len(payload)==(r+9)//8;S=c==(H if a else Q);assert (L and S)==(payload==raw);return bits,raw.hex(),r,L,S
if __name__=='__main__':
    a=leaf(F(1,2),0,1);b=leaf(F(1,4),H,2);c=ddic(F(1,2),0,b'\x20');d=ddic(F(1,2),0,b'\x00');e=ddic(F(1,2),0,b'\x20\x00');f=ddic(F(1,4),0,b'\x20');g=ddic(F(1,4),0,b'\x40');assert a==(0,1,True) and b=='forbidden' and c[1]=='20' and d[-2:]==(True,False) and e[-2:]==(False,True) and f[1]=='40' and g[-2:]==(True,True);print(json.dumps([a,b,c,d,e,f,g]))
