"""Prepare a bounded text request or decode a local client log."""
from pathlib import Path
import argparse,hashlib,re,struct

def encode(tokenizer,question,limit):
    if not question.strip():raise ValueError('empty question')
    body=tokenizer.encode(question,add_special_tokens=False).ids
    if any(i>=151643 for i in body):raise ValueError('reserved token')
    ids=[151644,872,198]+body+[151645,198,151644,77091,198,151667,271,151668,271]
    if not 1<=limit<=129-len(ids):raise ValueError('prompt plus output exceeds 128 input positions')
    return struct.pack('<%dI'%(len(ids)+1),limit,*ids)

def decode(tokenizer,log):
    end=re.findall(r'^generation prompt (\d+) predicted (\d+) stop (eos|limit)$',log,re.M)
    if len(end)!=1:raise ValueError('missing completion')
    n,m,stop=end[0]
    if int(n)<1 or int(m)<1:raise ValueError('nonpositive length')
    rows=re.findall(r'^position (\d+) calls \d+ us \S+ predicted (-?\d+)$',log,re.M)
    if len(rows)!=int(n)+int(m)-1 or not 1<=len(rows)<=128:raise ValueError('positions')
    ids=[]
    for i,(pos,token) in enumerate(rows):
        if int(pos)!=i:raise ValueError('ordering')
        if i<int(n)-1:
            if int(token)!=-1:raise ValueError('early prediction')
        elif 0<=int(token)<151936:ids.append(int(token))
        else:raise ValueError('invalid token')
    if any(i in (151645,151643) for i in ids[:-1]):raise ValueError('early termination')
    if len(ids)!=int(m) or ((ids[-1] in (151645,151643))!=(stop=='eos')):raise ValueError('stop')
    return tokenizer.decode(ids,skip_special_tokens=True)

if __name__=='__main__':
    from tokenizers import Tokenizer
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tokenizer',type=Path)
    p.add_argument('mode',choices=('encode','decode'))
    p.add_argument('file',type=Path)
    p.add_argument('--question')
    p.add_argument('--limit',type=int,default=24)
    a=p.parse_args()
    if hashlib.sha256(a.tokenizer.read_bytes()).hexdigest()!='aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4':raise ValueError('tokenizer version')
    t=Tokenizer.from_file(str(a.tokenizer))
    if a.mode=='encode':
        data=encode(t,a.question or '',a.limit)
        with a.file.open('xb') as f:f.write(data)
        print('prompt',len(data)//4-1,'maximum predictions',a.limit)
    else:print(decode(t,a.file.read_text()))
