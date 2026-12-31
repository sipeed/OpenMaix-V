"""Report repeated calls on one graph. CSV values are microseconds."""
import argparse,csv,statistics as st,math
from pathlib import Path

def read(p):
    with p.open(newline='') as f:
        src=list(csv.DictReader(f))
    if len(src)!=208:
        raise ValueError("expected 208 records")
    samples=[]
    for i,row in enumerate(src):
        flag=int('01101001'[i%8])
        us=float(row['us'])
        if not math.isfinite(us) or us<=0 or (row['call'],row['kind'],row['flag'],row['correct'])!=(str(i),'warm' if i<8 else 'timed',str(flag),'1'):
            raise ValueError(f'invalid call {i}')
        if i>=8:samples.append((flag,us))
    return samples

def stats(a):
    return len(a),min(a),st.median(a),sorted(a)[math.ceil(.95*len(a))-1],max(a)

def draw(rows,p,en):
    def text(x,y,s,size=19,color='#16334c',anchor='start',weight=400):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{s}</text>')
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 464" font-family="sans-serif">','<rect width="1024" height="464" fill="#f7fafc" rx="18"/>']
    text(34,45,'One graph, 200 timed calls' if en else '同一张图，200 次计时',28,weight=700)
    text(982,44,'Time per call (µs)' if en else '单次调用耗时（微秒）',20,anchor='end')
    colors=['#006e69','#944006']
    names=['Copy X','32 matrix products'] if en else ['直接复制输入','执行 32 次矩阵乘']
    for f in (0,1):
        med=st.median(t for a,t in rows if a==f)
        x=36+450*f
        label=('median' if en else '中位数')+f' {med:.1f} µs'
        text(x,90,names[f]+'  ·  '+label,21,colors[f],weight=600)
    high=math.ceil(max(t for _,t in rows)/300)*300
    def y(v):return 385-260*v/high
    def x(i):return 94+864*i/199
    for i in range(7):
        v=high*i//6
        svg.append(f'<path d="M85 {y(v)}H974" stroke="#d1dee6"/>')
        text(72,y(v)+6,v,17,anchor='end')
    for i in (0,49,99,149,199):text(x(i),413,i+1,17,anchor='middle')
    for i,(flag,t) in enumerate(rows):
        svg.append(f'<circle cx="{x(i):.2f}" cy="{y(t):.2f}" r="3.4" fill="{colors[flag]}"><title>#{i+1} · {names[flag]} · {t:.3f} µs</title></circle>')
    text(510,448,'Call number after 8 warmups' if en else '计时序号（已去掉 8 次预热）',18,anchor='middle')
    p.write_text('\n'.join(svg+['</svg>','']),encoding='utf8')

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('csv',type=Path)
    ap.add_argument('--svg',type=Path)
    ap.add_argument('--en',action='store_true')
    a=ap.parse_args()
    rows=read(a.csv)
    t=[[us for i,us in rows if i==f] for f in (0,1)]
    print('flag count min median p95 max (us)')
    for f,v in enumerate(t):
        n,*s=stats(v)
        print(f,n,*(f'{x:.4f}' for x in s))
    d=[b-a for a,b in zip(*t,strict=True)]
    print('median paired delta (us)',st.median(d),'positive pairs',sum(x>0 for x in d))
    if a.svg:
        if a.svg.resolve()==a.csv.resolve() or a.svg.suffix!='.svg':ap.error('choose a separate .svg file')
        draw(rows,a.svg,a.en)
