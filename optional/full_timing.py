"""Validate a single complete client log and split prompt, generation and graph times."""
import argparse,json,math,re
from pathlib import Path
from .qwen_audit import EXPECTED

def summarize(log,case=None):
    prompt,tokens=24,EXPECTED
    if case is not None:
        prompt,tokens=case['prompt_count'],case['predictions']
        limit=case['limit']
        if (type(prompt)!=int or type(limit)!=int or not isinstance(tokens,list)
            or not 1<=prompt<=128 or not 1<=len(tokens)<=limit<=129-prompt
            or not all(type(t)==int and 0<=t<151936 for t in tokens)):raise ValueError('request')
        ends=(151645,151643)
        stop='eos' if tokens[-1] in ends else 'limit'
        if any(t in ends for t in tokens[:-1]) or (stop=='limit' and len(tokens)!=limit):raise ValueError('stop')
        if [r for r in log.splitlines() if r.startswith('generation ')]!=[
            f'generation prompt {prompt} predicted {len(tokens)} stop {stop}']:raise ValueError('generation')
    outputs=len(tokens)
    positions=prompt+outputs-1
    n=positions*36
    nbytes=4*(n*2560+outputs*151936)
    rows=re.findall(r'^position (\d+) calls (\d+) us (\S+) predicted (-?\d+)$',log,re.M)
    init=re.findall(r'^init_us (\S+)$',log,re.M)
    graph=re.findall(r'^(\w+) (\d+) sync_us (\S+)$',log,re.M)
    names={k for k,_,_ in graph}
    packed='score4' in names
    wide='linear2560x8' in names
    folded='linear9728r' in names
    if len(rows)!=positions or len(init)!=1 or len(graph)!=len(names):raise ValueError('incomplete log')
    def ms(s):
        x=float(s)/1000
        if not math.isfinite(x) or x<0:raise ValueError('duration')
        return x
    elapsed=[]
    per_layer=29 if wide else 37 if packed else 54
    if folded:
        if not packed:raise ValueError('requires packed')
        per_layer-=2
    for i,(pos,count,t,pred) in enumerate(rows):
        if int(pos)!=i or int(count)!=36*per_layer+(39 if wide else 76)*(i>=prompt-1):raise ValueError('position count')
        if int(pred)!=(-1 if i<prompt-1 else tokens[i-prompt+1]):raise ValueError('choice')
        elapsed.append(ms(t))
    if min(elapsed)<=0:raise ValueError('zero duration')
    verified=re.findall(r'^verified_bytes (\d+)$',log,re.M)
    measured=re.findall(r'^compared_bytes (\d+)$',log,re.M)
    reports=[line.split() for line in log.splitlines() if line.startswith('compare ')]
    errors=[]
    if verified==[str(nbytes)] and not measured and not reports:
        validation='byte_exact'
    elif case is None and not verified and measured==['16289792'] and len(reports)==1124:
        validation='measured'
        expected=[(i,j) for i in range(31) for j in range(36+int(i>=23))]
        for fields,(i,j) in zip(reports,expected):
            _,pos,layer,count,rel,cos,peak=fields
            k=int(count)
            r,c,m=map(float,(rel,cos,peak))
            if (int(pos)!=i or int(layer)!=j or not 0<=k<=(151936 if j==36 else 2560)
                or not all(map(math.isfinite,(r,c,m))) or r<0 or m<0 or abs(c)>1.0000001
                or (not k and (r or m or abs(c-1)>1e-6))):raise ValueError('comparison row')
            if k:errors.append(dict(position=i,layer=j,count=k,relative_l2=r,cosine=c,maximum=m))
    else:raise ValueError('comparison')
    tiles=(9,1,3) if wide else (14,2,5)
    head=outputs*(38 if wide else 75)
    count=n*sum(tiles)+head
    size=2*(n*sum(k*v for k,v in zip((2560,4096,9728),tiles))+2560*head)
    expected_flush=(str(count),str(size))
    if re.findall(r'^projection_flushes (\d+) bytes (\d+)$',log,re.M)!=[expected_flush]:raise ValueError('flushes')
    counts=dict(add=2*n,gate1536=n,gate4096=2*n,headrot=10*n,linear2560=outputs,linear2560x2=2*n,
                linear2560x3=2*n,linear2560x4=10*n+outputs*74,linear4096=0,linear4096x2=n,
                linear4096x3=n,linear9728=5*n,rms=2*n+outputs,score128=8*n,value128=8*n)
    if packed:counts.update(gate1536=0,gate4096=0,headrot=0,score128=0,value128=0,
                            gate4=n,rot2=5*n,score4=2*n,value2=4*n)
    if wide:
        if not packed:raise ValueError('wide requires packed')
        counts.update(linear2560x4=0,linear2560x8=5*n+outputs*37,linear4096x2=0,linear4096x3=0,
                      linear4096x5=n,linear9728=n,linear9728x2=2*n)
    expected_residual=[]
    if folded:
        expected_residual=[(str((4 if wide else 7)*n),str(20480*n))]
        counts['add']=0
        for name in (('linear4096x5','linear9728x2','linear9728') if wide
                     else ('linear4096x2','linear4096x3','linear9728')):
            counts[name+'r']=counts[name]
            counts[name]=0
    residual_lines=[line for line in log.splitlines() if line.startswith('residual_flushes ')]
    if residual_lines!=[f'residual_flushes {c} bytes {b}' for c,b in expected_residual]:
        raise ValueError('residual flushes')
    if {k:int(v) for k,v,_ in graph}!=counts:raise ValueError('graph counts')
    sync={k:ms(v) for k,_,v in graph}
    total=sum(elapsed)
    if not 0<sum(sync.values())<=total:raise ValueError('sync')
    parts={}
    lines=[row for row in log.splitlines() if row.startswith('parts_us ')]
    if lines:
        row=lines[0].split()
        if len(lines)!=1 or row[1::2]!=['pack','flush','guards','readback','compare','other'] or len(row)!=13:
            raise ValueError('timer fields')
        parts={k:ms(v) for k,v in zip(row[1::2],row[2::2])}
        if abs(sum(parts.values())+sum(sync.values())-total)>0.005:raise ValueError('timer sum')
    if case is not None:
        def rate(xs):return 1000*len(xs)/sum(xs) if xs else None
        return dict(parts_ms=parts,validation=validation,verified_bytes=nbytes,calls=sum(counts.values()),
                    prompt_count=prompt,predicted=outputs,stop=stop,init_ms=ms(init[0]),positions_ms=elapsed,
                    first_prediction_ms=sum(elapsed[:prompt]),following_per_s=rate(elapsed[prompt:]),
                    following_content_per_s=rate(elapsed[prompt:-1] if stop=='eos' else elapsed[prompt:]),
                    sync_ms=sum(sync.values()),total_ms=total,graph_ms=sync)
    return dict(parts_ms=parts,validation=validation,first_difference=errors[0] if errors else None,
                rows_different=len(errors),values_different=sum(e["count"] for e in errors),
                largest_relative_l2=max((e["relative_l2"] for e in errors),default=0),
                calls=sum(counts.values()),init_ms=ms(init[0]),positions_ms=elapsed,
                first_prediction_ms=sum(elapsed[:24]),following_seven_ms=sum(elapsed[24:]),
                following_seven_per_s=7000/sum(elapsed[24:]),following_six_without_end_per_s=6000/sum(elapsed[24:30]),
                sync_ms=sum(sync.values()),other_ms=total-sum(sync.values()),total_ms=total,graph_ms=sync)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('--case',type=Path,help='expected request length, limit and prediction IDs for strict generate')
    a=p.parse_args()
    print(json.dumps(summarize(a.log.read_text(),json.loads(a.case.read_text()) if a.case else None),indent=2))
