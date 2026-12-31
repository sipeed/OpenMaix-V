"""Render one complete measurement log. No activation or weight input."""
from .full_timing import summarize
import argparse
from pathlib import Path
from html import escape

def draw(log,en):
    d=summarize(log)
    if d['validation']!='measured':raise ValueError('requires measured log')
    values=[0.]*31
    scores={}
    for line in log.splitlines():
        if not line.startswith('compare '):continue
        _,a,b,_,r,_,_=line.split()
        i=int(a)
        if int(b)==36:scores[i]=float(r)
        else:values[i]=max(values[i],float(r))
    assert len(scores)==8
    def lang(c,e):return e if en else c
    title=lang('各位置的耗时和数值差异','Position times and numerical differences')
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="490" viewBox="0 0 990 490" role="img">',f'<title>{title}</title>',
       '<rect x="0" y="0" width="990" height="490" fill="#fafbf9"/>',
       '<g font-family="system-ui,sans-serif" fill="#162a40">']
    def text(x,y,v,size=14,extra=''):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" {extra}>{escape(v)}</text>')
    text(28,34,title,23,'font-weight="700"')
    text(28,60,lang('位置 23 产生首次预测，随后 7 次预测含结束词。位置从 0 开始。',
                    'Position 23 makes the first prediction. The next seven include the end token. Indices start at zero.'))
    s.append('<rect x="770" y="75" width="191" height="334" fill="#e6f3f0"/>')
    text(28,100,lang('每个位置的计时（毫秒）','Time per position (ms)'),16)
    text(28,277,lang('相对 L2（%）　蓝柱为该位置 36 层中最大值，橙点为词表分数',
                    'Relative L2 (%)     Blue bars show the largest over 36 layers. Orange dots show vocabulary scores.'),15)
    times=d['positions_ms']
    for base,arr,top in [(231,times,max(times)),(407,values,max(max(values),max(scores.values())))]:
        scale=110/max(top,1e-12)
        for f in (0,.5,1):
            y=base-110*f
            text(112,y+5,f'{f*top:.1f}' if base==231 else f'{f*top*100:.3g}',13,'text-anchor="end"')
            s.append(f'<path d="M120 {y}H961" stroke="#cfd9dc" stroke-width="1"/>')
        for i,v in enumerate(arr):
            x=126+i*27
            height=scale*v
            ink=('#12645d' if i>=24 else '#31887d') if base==231 else '#416ea8'
            tip=f'{i} · {v:.3f} ms' if base==231 else f'{i} · {100*v:.5g}%'
            s.append(f'<rect x="{x}" y="{base-height:.3f}" width="18" height="{height:.3f}" fill="{ink}"><title>{tip}</title></rect>')
            if base==407:
                text(x+9,431,str(i),12,'text-anchor="middle"')
                if i in scores:
                    s.append(f'<circle cx="{x+9}" cy="{base-scale*scores[i]:.3f}" r="5" stroke="white" fill="#bc5114"><title>{i} · {100*scores[i]:.5g}%</title></circle>')
    text(28,466,lang('单题、单轮。位置计时包含误差计算，不含装入、传输和日志写出。',
                     'One prompt and one run. Timing includes error calculations and excludes loading, transfer and log writes.'))
    return '\n'.join(s+['</g></svg>'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--en',action='store_true')
    a=p.parse_args()
    image=draw(a.log.read_text(),a.en)
    with a.out.open('x') as f:f.write(image)
