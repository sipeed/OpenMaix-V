"""Plot the seven stages from the median-total sample of each host test."""
import json,argparse
from pathlib import Path

def chart(data,en):
    if data.get('host_only') is not True:raise ValueError('host report required')
    def tr(a,b):return b if en else a
    keys=['route','dispatch','gate_up','activation','down','merge','overhead']
    captions=tr(['路由','调度','门与上投影','门激活','下投影','合并','其余'],['Router','Dispatch','Gate + up','Activation','Down','Merge','Other'])
    colors=['#663399','#d26b31','#066e81','#f4bd52','#345392','#b65d88','#919caf']
    title=tr('35B 第 0 层专家计算耗时','35B layer 0 expert timings')
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="960" height="560" viewBox="0 0 960 560" role="img"><title>{title}</title><rect width="960" height="560" rx="14" fill="#f4f8fc"/><g font-family="system-ui,sans-serif" fill="#173553">']
    def label(x,y,text,sz=16,weight=400):
        svg.append(f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{weight}">{text}</text>')
    label(32,41,title,26,700)
    label(32,69,tr('主机模拟 · 合成输入 · 各组单独定标 · 显示总耗时居中的一轮','Host simulation · synthetic inputs · scale per pair · median-total run'),17)
    for i,name in enumerate(captions):
        x=32+131*i
        svg.append(f'<rect x="{x}" y="91" width="15" height="15" fill="{colors[i]}"/>')
        label(x+23,105,name)
    for j,name in enumerate(['one','repeat16','mixed16']):
        rows=data['cases'][name]['samples']
        summary=[]
        for mode in ('serial','grouped'):
            samples=[a for a in rows if a['mode']==mode]
            if not len(samples)%2:raise ValueError('use an odd repeat count')
            for sample in samples:
                ns=sample['ns']
                if set(ns)!=set(keys) or any(type(v)!=int or v<0 for v in ns.values()):raise ValueError('stage')
            mid=sorted(samples,key=lambda a:sum(a['ns'].values()))[len(samples)//2]
            summary.append(mid)
        totals=[sum(m['ns'].values())/1e6 for m in summary]
        if min(totals)<=0:raise ValueError('time')
        y=148+135*j
        case=tr(['单个输入','同一输入重复 16 次','16 个不同输入'],['One input','16 repeated inputs','16 distinct inputs'])[j]
        count=[int(a['dispatches']) for a in summary]
        label(32,y,case,19,650)
        label(370,y,tr('专家任务','Expert batches')+f'  {count[0]} → {count[1]}')
        label(780,y,f'{totals[0]/totals[1]:.3f}×',19,650)
        for i,m in enumerate(summary):
            top=y+15+36*i
            label(32,top+17,tr(['逐个','分组'],['Serial','Grouped'])[i])
            x=134
            for k,key in enumerate(keys):
                ms=m['ns'][key]/1e6
                width=ms/max(totals)*625
                svg.append(f'<rect x="{x:.3f}" y="{top}" width="{width:.3f}" height="23" fill="{colors[k]}"><title>{captions[k]} {ms:.4f} ms</title></rect>')
                x+=width
            label(780,top+17,f'{totals[i]:,.2f} ms')
        print(name,count,totals,totals[0]/totals[1])
    label(32,534,tr('倍数为逐个耗时除以分组耗时。计时不含加载和量化。','Ratio = serial / grouped. Loading and quantization are excluded.'))
    return ''.join(svg)+'</g></svg>'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('svg',type=Path)
    p.add_argument('--en',action='store_true')
    args=p.parse_args()
    with args.svg.open('x') as f:f.write(chart(json.loads(args.report.read_text()),args.en))
