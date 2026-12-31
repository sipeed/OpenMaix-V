"""Plot the eighteen paired prefix measurements in chronological order."""
from .compare8 import summarize,ORDER
from pathlib import Path
from html import escape
import math,argparse

def draw(log,en):
    d=summarize(log)['schedules']
    def tr(zh,eng):return eng if en else zh
    lo=min(x['min_ms'] for x in d.values())
    hi=max(x['max_ms'] for x in d.values())
    tick=10**math.floor(math.log10(max(hi-lo,1)/4))
    step=next(n*tick for n in (1,2,5,10) if n*tick*5>=hi-lo)
    bottom=math.floor(lo/step)*step
    top=math.ceil(hi/step)*step
    if top==bottom:top+=step
    def y(v):return 380-(v-bottom)*234/(top-bottom)
    title=tr('六种顺序下的前缀耗时','Prefix times in six run orders')
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="490" viewBox="0 0 990 490" role="img">',
       f'<title>{title}</title><rect width="990" height="490" fill="#f8fafb"/>',
       '<g font-family="system-ui,sans-serif" fill="#143148">']
    def text(x,z,v,size=15,a='start'):
        s.append(f'<text x="{x}" y="{z}" font-size="{size}" text-anchor="{a}">{escape(v)}</text>')
    text(30,42,title,24)
    text(30,73,tr('每段仅前 8 个位置和前 8 层，含逐层核对，不含装入和清缓存。','First 8 positions and 8 layers only. Layer checks included. Setup and cache reset excluded.'))
    colors={37:'#155382',29:'#007963',27:'#a04d17'}
    for j,(k,c) in enumerate(colors.items()):
        x=44+j*314
        s.append(f'<circle cx="{x}" cy="107" r="7" fill="{c}"/>')
        label=tr(f'每层 {k} 次 · 中位数 ',f'{k} calls/layer · median ')
        text(x+16,113,label+f'{d[k]["median_ms"]:.2f} ms')
    for i in range(round((top-bottom)/step)+1):
        v=bottom+i*step
        z=y(v)
        s.append(f'<path d="M80 {z}H954" stroke="#d2dde6"/>')
        text(69,z+5,f'{v:g}',14,'end')
    text(29,131,'ms',13)
    for r,sequence in enumerate(ORDER):
        mid=150+145*r
        if r:
            s.append(f'<path d="M{mid-72} 146V380" stroke="#adbdc8" stroke-dasharray="4 4"/>')
        for j,k in enumerate(sequence):
            x=mid+38*(j-1)
            s.append(f'<circle cx="{x}" cy="{y(d[k]["times_ms"][r]):.2f}" r="7" fill="{colors[k]}"/>')
            text(x,404,str(k),14,'middle')
        text(mid,430,tr(f'第 {r+1} 轮',f'Round {r+1}'),14,'middle')
    text(30,469,tr('每个点对应一次计时。横向按执行顺序排列，点下数字为每层调用数。','One timing per point in execution order. Numbers below indicate calls per layer.'))
    return '\n'.join(s+['</g></svg>',''])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--en',action='store_true')
    a=p.parse_args()
    a.out.write_text(draw(a.log.read_text(),a.en))
