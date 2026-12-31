"""Compile a bounded Python subset to dispatcher assembly. Never evaluates the source."""
import argparse
import ast
from pathlib import Path
from .dispatch import assemble,little_endian,simulate


def compile_source(source):
    if len(source)>32768:
        raise ValueError('source too long')
    tree=ast.parse(source)
    if len(list(ast.walk(tree)))>2048:
        raise ValueError('program too large')
    lines=['ADD target=0 immediate=0']
    symbols={}
    defined=set()
    seq=0
    budget=2
    def constant(t,maximum=0xffffffff):
        if isinstance(t,ast.Constant) and type(t.value)==int and 0<=t.value<=maximum:
            return t.value
        raise ValueError(f'expected literal 0..{maximum} at line {t.lineno}')
    def variable(t):
        if not isinstance(t,ast.Name) or t.id not in defined:
            raise ValueError('expected a variable assigned on every path')
        return symbols[t.id]
    def allocate(name):
        if name in ('range','nop','bypass','_'):
            raise ValueError('reserved name')
        if name not in symbols:
            if len(symbols)>=24:
                raise ValueError('register limit')
            symbols[name]=len(symbols)+1
        return symbols[name]
    def call(t,name):
        return (isinstance(t,ast.Call) and isinstance(t.func,ast.Name) and
                t.func.id==name and len(t.args)==1 and not t.keywords)
    def lower(body,depth=0,weight=1):
        nonlocal seq,budget
        if depth>6:
            raise ValueError('nesting limit')
        for s in body:
            seq+=1
            mark=f'b{seq}'
            if isinstance(s,ast.Assign) and len(s.targets)==1 and isinstance(s.targets[0],ast.Name):
                name=s.targets[0].id
                dest=allocate(name)
                if isinstance(s.value,ast.Name):
                    lines.append(f'ADD mode=2 source={variable(s.value)} target={dest}')
                else:
                    lines.append(f'ADD target={dest} immediate={constant(s.value)}')
                defined.add(name)
                budget+=weight
            elif isinstance(s,ast.AugAssign) and isinstance(s.op,ast.Add):
                lines.append(f'ADD mode=1 target={variable(s.target)} immediate={constant(s.value)}')
                budget+=weight
            elif isinstance(s,ast.For) and isinstance(s.target,ast.Name) and s.target.id=='_' and call(s.iter,'range') and not s.orelse:
                n=constant(s.iter.args[0],4096)
                counter=25+depth
                before=defined.copy()
                lines.extend([f'ADD target={counter} immediate={n}',f'{mark}: BRANCH_Z reg={counter} offset=@{mark}done'])
                lower(s.body,depth+1,weight*n)
                lines.extend([f'ADD mode=1 target={counter} immediate=4294967295',f'JUMP reg=0 offset=@{mark}',f'{mark}done:'])
                if n==0:defined.intersection_update(before)
                budget+=weight*(2+3*n)
            elif isinstance(s,ast.If):
                lines.append(f'BRANCH_Z reg={variable(s.test)} offset=@{mark}else')
                before=defined.copy()
                lower(s.body,depth+1,weight)
                yes=defined.copy()
                defined.clear()
                defined.update(before)
                lines.extend([f'JUMP reg=0 offset=@{mark}end',f'{mark}else:'])
                lower(s.orelse,depth+1,weight)
                defined.intersection_update(yes)
                lines.append(f'{mark}end:')
                budget+=2*weight
            elif isinstance(s,ast.Expr) and (call(s.value,'nop') or call(s.value,'bypass')):
                n=constant(s.value.args[0],400)
                suffix='after' if call(s.value,'bypass') else 'start'
                lines.extend([f'JUMP reg=0 offset=@{mark}{suffix}',f'{mark}start:']+['NOP']*n+[f'{mark}after:'])
                budget+=weight*(n+1)
            else:
                raise ValueError(f'unsupported statement at line {s.lineno}')
            if budget>100000 or len(lines)>8192:
                raise ValueError('program exceeds step or size limit')
    lower(tree.body)
    lines.append('EXIT')
    listing='\n'.join(lines)
    return listing,assemble(listing),{k:v for k,v in symbols.items() if k in defined}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('file',type=Path)
    cli.add_argument('--emit',choices=['asm','hex','run'],default='asm')
    args=cli.parse_args()
    try:
        if args.file.stat().st_size>32768:
            raise ValueError('file too long')
        listing,words,names=compile_source(args.file.read_text(encoding='utf-8'))
        if args.emit=='asm':
            print(listing)
        elif args.emit=='hex':
            print(little_endian(words).hex(' ',8))
        else:
            result=simulate(words,limit=100000)
            print({k:result['registers'][v] for k,v in names.items()})
            print(result['counts'])
    except (ValueError,SyntaxError,OSError,RecursionError) as err:
        cli.error(str(err))
