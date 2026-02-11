import csv
import numpy as np
import matplotlib.pyplot as plt
import math
from codes import *

def oparse(text):
    def skip_ws(text, i):
        while i < len(text) and text[i].isspace():
            i+=1
        return i
    def isid(c): return c.isalnum() or c == '_'
    def parse_object_inner(text, i):
        if i >= len(text): raise Exception(f"Expected expression at end of {text}")
        if text[i].isnumeric():
            ii = i
            dotted = False
            while i < len(text) and text[i].isnumeric():
                i+=1
            if text[i] == '.':
                dotted = True
                i += 1
                while i < len(text) and text[i].isnumeric():
                    i+=1
            if dotted: return i, float(text[ii:i])
            else:      return i, int(text[ii:i])
        if isid(text[i]):
            name = ''
            while i < len(text) and isid(text[i]):
                name += text[i]
                i+=1
            return i, name
        if text[i] == '(': 
            o = {}
            i+=1
            i = skip_ws(text, i)
            while True:
                name = ''
                while i < len(text) and isid(text[i]):
                    name += text[i]
                    i+=1
                i = skip_ws(text, i)
                if i >= len(text): return i, o
                if text[i] == '=':
                    i += 1
                    i = skip_ws(text, i)
                    i, o[name] = parse_object_inner(text, i)
                    i = skip_ws(text, i)
                    if i >= len(text): return i, o
                else:
                    o['_'] = name
                if text[i] == ')':
                    return i+1, o
                if text[i] != ';':
                    raise Exception(f"Expected semicolon at col {i} of {text}")
                i += 1
                i = skip_ws(text, i)
        raise Exception(f"Expected expression at col {i} of {text}")
    i = skip_ws(text, 0)
    _, o = parse_object_inner(text, i)
    return o

def odump(o):
    if isinstance(o, float):
        return f"{o:.5f}"
    if isinstance(o, int):
        return f"{o}"
    if isinstance(o, str):
        return o
    s = '('
    v = False
    if "_" in o.keys():
        s += o["_"]
        v = True
    for k in o.keys():
        if k == '_': continue
        if v: s += '; '
        s += f"{k}={odump(o[k])}"
        v = True
    s += ')'
    return s

def or_else(o, key, value):
    return o[key] if key in o else value

def true_run(o, trials):
    def source_from_object(o):
        if o == 'normal': return lambda n: np.random.randn(n)
    code = SparseRegressionCode.from_object(o['code'])
    src = source_from_object(or_else(o, 'src', 'normal'))
    encoder = None
    if o['_'] == 'greedy':
        encoder = GreedyEncoder(code)
    elif o['_'] == 'amp':
        encoder = AMPEncoder(code, factor=o['factor'], iters=o['iters'], lamda=or_else(o, 'lambda', 1))
    elif o['_'] == 'dif0':
        encoder = Diffusion0Encoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=or_else(o, 'lambda', 1))
    elif o['_'] == 'difa':
        encoder = DiffusionAEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=or_else(o, 'lambda', 1))
    elif o['_'] == 'difb':
        encoder = DiffusionBEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=or_else(o, 'lambda', 1))
    # elif o['_'] == 'difab':
    #     encoder = ABDiffusionEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=o['lambda'], debug=or_else(o, 'debug', False))
    # elif o['_'] == 'difb':
    #     encoder = BDiffusionEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=o['lambda'], debug=or_else(o, 'debug', False))
    # elif o['_'] == 'difm':
    #     encoder = MDiffusionEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=o['lambda'], debug=or_else(o, 'debug', False))
    Ds = np.zeros(trials)
    us = np.zeros(trials)
    pus = np.zeros(trials)
    for t in range(trials):
        y = src(code.n)
        qbeta, Ds[t], us[t], pus[t] = encoder.encodeu(y)
    return trials, Ds.mean(), Ds.std(), us.mean(), us.std(), pus.mean(), pus.std()

db = {}
def run(o, trials):
    def merge_entries(a, b):
        c = [0]*len(a)
        c[0] = a[0]+b[0]
        for i in range(1, len(a), 2):
            c[i] = (a[i]*a[0] + b[i]*b[0])/c[0]
            c[i+1] = math.sqrt((a[0]*a[i+1]**2 + b[0]*b[i+1]**2 + a[0]*(a[i]-c[i])**2 + b[0]*(b[i]-c[i])**2)/c[0])
        return c
    ostr = odump(o)
    if ostr in db:
        a = db[ostr]
        if trials <= a[0]: return a[1:]
        b = true_run(o, trials-a[0])
        print(f'RUN {trials-a[0]} trials of {ostr}')
        db[ostr] = merge_entries(a, b)
    else:
        print(f'RUN {trials} trials of {ostr}')
        db[ostr] = true_run(o, trials)
    return db[ostr][1:]

def dbread():
    global db
    try:
        f = open('data.tsv', 'r')
        reader = csv.reader(f, delimiter='\t')
        for row in reader:
            head = row[0].strip()
            if head[0] != '#':
                db[head] = [
                    int(row[1]),
                    float(row[2]), float(row[3]),
                    float(row[4]), float(row[5]),
                    float(row[6]), float(row[7]),
                ]
        f.close()
    except Exception as e:
        pass

def dbwrite():
    f = open('data.tsv', 'w')
    ml = max(len(k) for k in db.keys())
    head = '# Algorithm specification '
    f.write(head + ' '*(ml-len(head)) + '\tn_trials\tD                \tsD               \tqe               \tsqe              \tpu              \tspu              \n')
    for k in db.keys():
        others = '\t'.join("%.15f" % col for col in db[k][1:])
        kt = k + ' '*(ml-len(k))
        f.write(f'{kt}\t{db[k][0]:7d}\t{others}\n')
    f.close()

def rund(ostr, trials):
    return run(oparse(ostr), trials)[0]

def runds(ostr, trials):
    return run(oparse(ostr), trials)[:2]

# def plotd(R, ostr, trials, *args, **kwargs):
#     # run(oparse(ostr), trials)[0]
#     o = oparse(ostr)
#     M, L = o['code']['M'], o['code']['L']
#     ns = np.astype(L*math.log(M)/R, np.int32)
#     factors = rate_to_factor(R)
#     d = np.zeros(len(R))
#     sd = np.zeros(len(R))
#     for i, (n, factor) in enumerate(zip(ns, factors)):
#         o['code']['n'] = n.item()
#         if o['_'] == 'amp': o['factor'] = factor.item()
#         data = run(o, trials)
#         d[i] = data[0]
#         sd[i] = data[1]
#     plt.plot(R, d, *args, **kwargs)

def run_main(main):
    print("Loaded!")
    dbread()
    try:
        main()
    except Exception as e:
        dbwrite()
        print('Saved from exception')
        raise e
    dbwrite()