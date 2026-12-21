"""Synthetic D3 unit fixture, reserved test profile FE; not an image profile."""
from hashlib import sha256
from struct import pack
cuts=[0xc0000000,0x80000000]
print('u32 big endian cut digest',sha256(pack('>II',*cuts)).hexdigest())
H=1<<31;Q=H//2;l=0;h=2*H-1;pending=0;out='';c=H;r=0
for bit,f in zip([0,1],cuts):
    cut=l+(((h-l+1)*f)>>32)
    if bit:l=cut
    else:h=cut-1
    assert l<=c<=h
    while True:
        if h<H or l>=H:
            b=int(l>=H);out+=str(b)+str(1-b)*pending;pending=0;k=b*H
        elif l>=Q and h<3*Q:k=Q;pending+=1
        else:break
        r+=1;l,h,c=2*(l-k),2*(h-k)+1,2*(c-k)
assert (l,h,r,pending,c)==(Q,2*H-1,1,1,H)
b=int(l>=Q);out+=str(b)+str(1-b)*(pending+1);assert out=='100';payload=int(out.ljust(8,'0'),2).to_bytes(1,'big');d=b'\xd3\xfe'+len(payload).to_bytes(2,'big')+payload
assert d.hex()=='d3fe000180' and len(payload)==(r+9)//8 and c==(Q if l<Q else H)
print('E3 test packet',d.hex())
