"""Compare three complete, strict single-prompt timing records."""
from .full_timing import summarize
from pathlib import Path
import argparse

def draw(folder,en):
    def tr(zh,english):return english if en else zh
    title=tr('同一道短题的三次实板运行','Three hardware runs of the same short prompt')
    data=[summarize((folder/(k+'_device.txt')).read_text()) for k in ('table','wide','both')]
    if any(d['validation']!='byte_exact' or d['calls']!=n or not d['parts_ms']
           for d,n in zip(data,[41900,32676,30444])):raise ValueError('expected three strict runs')
    s=['<svg xmlns="http://www.w3.org/2000/svg" width="990" height="610" viewBox="0 0 990 610" role="img">',
       f'<title>{title}</title><rect width="990" height="610" fill="#f7fafc"/>',
       '<g font-family="system-ui,sans-serif" fill="#172f47">']
    def text(x,y,v,size=16,align='start'):
        s.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{align}">{v}</text>')
    text(35,44,title,25)
    text(35,76,tr('NV 查表版 · 31 个位置 · 36 层 · 计时包括逐层核对','NV table graphs · 31 positions · 36 layers · layer checks included'))
    for x,color,label in [(35,'#175379',tr('同步调用，含接口开销','Synchronous calls including API overhead')),
                          (487,'#087971',tr('同步调用之外的时间','Time outside synchronous calls'))]:
        s.append(f'<rect x="{x}" y="107" width="16" height="16" fill="{color}"/>')
        text(x+27,121,label)
    scale=670/max(d['total_ms'] for d in data)
    for i,d in enumerate(data):
        n=[37,29,27][i]
        y=185+i*126
        text(35,y+5,tr(f'每层 {n} 次',f'{n} calls/layer'),17)
        text(35,y+49,f'{d["calls"]:,} '+tr('次调用','calls'),14)
        x=176
        for k,color in [('sync_ms','#175379'),('other_ms','#087971')]:
            length=d[k]*scale
            s.append(f'<rect x="{x}" y="{y-24}" width="{length}" height="48" fill="{color}"/>')
            s.append(f'<text x="{x+length/2}" y="{y+6}" font-size="17" fill="#fff" text-anchor="middle">{d[k]/1000:.3f} s</text>')
            x+=length
        text(958,y+6,f'{d["total_ms"]/1000:.3f} s',19,'end')
        text(176,y+49,tr('首预测 ','First prediction ')+f'{d["first_prediction_ms"]/1000:.3f} s'+tr('    ·    后续七步 ','    ·    Next seven steps ')+f'{d["following_seven_per_s"]:.3f} '+tr('词元/秒','tokens/s'))
    text(35,541,tr('条长为所有位置计时之和，不含装入和位置之间的文件写入。','Bars sum position timers and exclude loading and file writes between positions.'))
    text(35,573,tr('每种调度只运行一次。后续七步包含结束词。','One run per schedule. The seven subsequent steps include the end token.'))
    return '\n'.join(s+['</g></svg>',''])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--en',action='store_true')
    a=p.parse_args()
    a.out.write_text(draw(a.folder,a.en))
