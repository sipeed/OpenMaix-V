"""Plot graph calls and the six time components reported by a strict run."""
import argparse
from pathlib import Path
from .full_timing import summarize

def draw(log,en):
    d=summarize(log)
    if d['validation']!='byte_exact' or not d['parts_ms']:raise ValueError('requires strict log with parts')
    def label(zh,eng):return eng if en else zh
    title=label('查表版 · 31 个位置的计算时间','Table graphs · compute time across 31 positions')
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="490" viewBox="0 0 990 490" role="img">',
       f'<title>{title}</title><rect width="990" height="490" fill="#f8fafb"/>',
       '<g font-family="system-ui,sans-serif" fill="#193044">']
    def text(x,y,v,size=15,end=False):
        anchor='end' if end else 'start'
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{v}</text>')
    total=d['total_ms']
    text(32,42,title,24)
    text(950,42,f'{total/1000:.3f} s',24,True)
    text(32,75,label('36 层 · 41,900 次同步调用 · 单轮，含逐层核对','36 layers · 41,900 synchronous calls · single run with layer checks'))
    text(843,111,'ms',15,True)
    text(950,111,label('占比','Share'),15,True)
    names=[label('同步调用','Sync calls'),label('输入打包','Input packing'),label('缓存刷新','Cache flush'),
           label('哨兵检查','Guard checks'),label('读回与检查','Readback and checks'),
           label('参考比对','Reference checks'),label('其他时间','Other time')]
    values=[d['sync_ms'],*d['parts_ms'].values()]
    for i,(name,value) in enumerate(zip(names,values)):
        y=139+43*i
        text(32,y+5,name,16)
        for length,color in [(1,'#e6edf2'),(value/total,'#205985' if i==0 else '#0e8377')]:
            s.append(f'<rect x="246" y="{y-9}" width="{length*490:.4f}" height="18" rx="3" fill="{color}"/>')
        text(843,y+5,f'{value:,.2f}',16,True)
        text(950,y+5,f'{100*value/total:.2f}%',16,True)
    text(32,449,label('条形以全部位置计时之和为 100%。同步调用含接口开销。','Bars use the sum of position timers as 100%. Synchronous calls include API overhead.'))
    text(32,472,label('不含装入和位置间的文件写入。','Excludes initialization and file writes between positions.'))
    return '\n'.join(s+['</g></svg>',''])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--en',action='store_true')
    a=p.parse_args()
    a.out.write_text(draw(a.log.read_text(),a.en))
