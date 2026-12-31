"""Paired tests of synthetic control words. Only host software is exercised."""
import json
from .control import unpack
from .dispatch import assemble,simulate


def handshake(programs,grant=0,limit=64):
    """Explicit hypotheses for a closed two-party test. No physical interrupt is sent."""
    if not 1<=len(programs)<=2 or type(limit) is not int or not 1<=limit<=1000:
        raise ValueError("invalid bounds")
    pc=[0]*len(programs)
    ready=[0]*len(programs)
    done=set()
    posts={}
    trace=[]
    interrupts=[]
    for tick in range(limit):
        current={}
        for c,words in enumerate(programs):
            if c in done or ready[c]>tick:
                continue
            if pc[c]>=len(words):
                raise ValueError("no EXIT")
            decoded=unpack(words[pc[c]])
            if decoded['other']:
                raise ValueError("unassigned bits")
            current[c]=(decoded['op'],decoded['values'])
        publish=[]
        for c,(op,f) in current.items():
            dur=1
            if op=="BARRIER":
                if len(current)!=len(programs) or any(n!="BARRIER" for n,_ in current.values()):
                    continue
            elif op=="SLEEP":
                dur=1+f["delay_minus_one"]
            elif op=="INTERRUPT":
                interrupts.append((tick,c))
            elif op=="WAIT_AUTH":
                if f["units"]&grant!=f["units"]:
                    continue
            elif op=="SEMAPHORE":
                if f["base"] or not f["shared"]:
                    raise ValueError("experiment requires shared slot and zero base")
                slot=f["index"]
                if f["mode"]==0:
                    publish.append(slot)
                elif posts.get(slot,0):
                    posts[slot]-=1
                else:
                    continue
            elif op=="EXIT":
                done.add(c)
            elif op!="NOP":
                raise ValueError("operation outside handshake experiment")
            trace.append(dict(core=c,pc=pc[c],name=op,ts=tick,dur=dur,unit="control"))
            pc[c]+=1
            ready[c]=tick+dur
        for slot in publish:
            posts[slot]=posts.get(slot,0)+1
        if len(done)==len(programs):
            break
    return dict(status="exited" if len(done)==len(programs) else "limit",pc=pc,
                events=trace,interrupts=interrupts,slots=posts,cycles=tick+1)


def experiment():
    rows=[]
    def add(name,source,control,measure,expected,profile="serial",grant=0):
        trials=[]
        for sources in (source,control):
            programs=[assemble(s) for s in sources]
            result=(simulate(programs[0]) if profile=="serial" else
                    handshake(programs,grant=grant))
            trials.append(dict(sources=sources,words=[[f"{w:016x}" for w in p] for p in programs],
                               measured=measure(result),events=result["events"]))
        seen=[t["measured"] for t in trials]
        if seen!=expected:
            raise ValueError(f"{name}: expected {expected}, got {seen}")
        rows.append(dict(name=name,profile=profile,grant=grant,trials=trials))
    def reg(r):
        return r["registers"][1]
    add("NOP",["NOP\nEXIT\nNOP"],["EXIT\nNOP\nNOP"],
        lambda r:r["counts"].get("NOP",0),[1,0])
    prefix="ADD target=0\nADD target=1 immediate=42\n"
    add("JUMP",[prefix+"JUMP reg=0 offset=@end\nADD target=1 immediate=99\nend: EXIT"],
        [prefix+"JUMP reg=0 offset=@next\nnext: ADD target=1 immediate=99\nEXIT"],reg,[42,99])
    branch="\nADD target=1 immediate=42\nBRANCH_Z reg=0 offset=@end\nADD target=1 immediate=99\nend: EXIT"
    add("BRANCH_Z",["ADD target=0 immediate=0"+branch],["ADD target=0 immediate=1"+branch],reg,[42,99])
    add("STM",[prefix+"STM reg=1 offset_words=4\nEXIT"],[prefix+"STM reg=1 offset_words=5\nEXIT"],
        lambda r:sorted(r["memory"]),[[16],[20]])
    add("EXIT",[prefix+"EXIT\nADD target=1 immediate=99\nEXIT"],
        [prefix+"NOP\nADD target=1 immediate=99\nEXIT"],reg,[42,99])
    add("SLEEP",["SLEEP delay_minus_one=0\nEXIT"],["SLEEP delay_minus_one=7\nEXIT"],
        lambda r:r['events'][-1]['ts'],[1,8],"hypothesis")
    add("INTERRUPT",["INTERRUPT\nEXIT"],["NOP\nEXIT"],lambda r:len(r["interrupts"]),[1,0],"hypothesis")
    add("WAIT_AUTH",["WAIT_AUTH units=2\nEXIT"],["WAIT_AUTH units=4\nEXIT"],
        lambda r:r["status"],["exited","limit"],"hypothesis",grant=2)
    add("BARRIER",["BARRIER\nEXIT","SLEEP delay_minus_one=2\nBARRIER\nEXIT"],
        ["BARRIER\nEXIT","SLEEP delay_minus_one=2\nNOP\nEXIT"],
        lambda r:r["status"],["exited","limit"],"hypothesis")
    send="SEMAPHORE mode=0 shared=1 index=7\nEXIT"
    recv="SEMAPHORE mode=1 shared=1 index="
    add("SEMAPHORE",[send,recv+"7\nEXIT"],[send,recv+"8\nEXIT"],
        lambda r:r["status"],["exited","limit"],"hypothesis")
    return dict(origin="sim",time_unit="model_cycle",hardware=False,tests=rows)


if __name__=="__main__":
    print(json.dumps(experiment(),indent=2))
