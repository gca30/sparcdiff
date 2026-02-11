import numpy as np
import matplotlib.pyplot as plt
# import sys
import math
from codes import *
# import os.path
import csv

def oparse(text):
    def skip_ws(text, i):
        while i < len(text) and text[i].isspace():
            i+=1
        return i
    def isid(c): return c.isalpha() or c == '_'
    def parse_object_inner(text, i):
        if i >= len(text): raise Exception(f"Expected expression at end of {text}")
        if isid(text[i]):
            name = ''
            while i < len(text) and isid(text[i]):
                name += text[i]
                i+=1
            return i, name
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

# saving into a data.tsv file
# It has the following columns, separated by tabs:
# RUN, TRIAL_COUNT, ERRORS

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
        # print(odump(o))
        encoder = AMPEncoder(code, factor=o['factor'], iters=o['iters'], lamda=or_else(o, 'lambda', 1))
    elif o['_'] == 'difab':
        encoder = ABDiffusionEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=o['lambda'], debug=or_else(o, 'debug', False))
    elif o['_'] == 'difb':
        encoder = BDiffusionEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=o['lambda'], debug=or_else(o, 'debug', False))
    elif o['_'] == 'difm':
        encoder = MDiffusionEncoder(code, totalt=o['t'], deltat=o['delta'], amp_iters=o['amp_iters'], amp_lamda=o['lambda'], debug=or_else(o, 'debug', False))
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

def rund(o, trials):
    return run(o, trials)[0]

def dbread():
    global db
    try:
        f = open('data.tsv', 'r')
        reader = csv.reader(f, delimiter='\t')
        for row in reader: 
            db[row[0].strip()] = [
                int(row[1]),
                float(row[2]), float(row[3]),
                float(row[4]), float(row[5]),
                float(row[6]), float(row[7]),
            ]
        f.close()
    except Exception as e:
        raise e

def dbwrite():
    f = open('data.tsv', 'w')
    ml = max(len(k) for k in db.keys())
    for k in db.keys():
        others = '\t'.join(str(col) for col in db[k])
        kt = k + ' '*(ml-len(k))
        f.write(f'{kt}\t{others}\n')
    f.close()

def run_tests():
    M = 32; L = 128
    R = np.arange(0.2, 1.45, 0.05)
    D = np.exp(-2*R)
    ns = np.astype(L*math.log(M)/R, np.int32)
    true_run(oparse(f'(difb; code=(M={M}; L={L}; n={ns[len(ns)//2]}; pa=(mod; a=0.85; f=0.7)); t=1.0; delta=0.1; lambda=1; amp_iters=10; debug=1)'), 5)
    true_run(oparse(f'(difab; code=(M={M}; L={L}; n={ns[-1]}; pa=(mod; a=0.85; f=0.7)); t=2.0; delta=0.1; amp_iters=8; lambda=1.1; debug=1)'), 5)

def run_plots():
    R = np.arange(0, 1.5, 0.05)
    D = np.exp(-2*R)
    plt.plot(R, D, label='$D^\\star(R)$')
    
    M = 32; L = 128
    R = np.arange(0.2, 1.45, 0.05)
    D = np.exp(-2*R)
    ns = np.astype(L*math.log(M)/R, np.int32)
    factors = np.sqrt(1-D)
    print(f"n between {ns[0].item()} and {ns[-1].item()}")
    plt.plot(R, [rund(oparse(
        f'(greedy; code=(M={M}; L={L}; n={n}; pa=greedy))'
    ), 200) for n in ns], '--', color='gray', label='Greedy')
    # data = np.array([run(oparse(f'(amp; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); factor={factors[i]}; iters=15)'), 100) for i, n in enumerate(ns)])
    # plt.plot(R, data[:,0], label='AMP')
    data = np.array([run(oparse(f'(amp; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); factor={factors[i]}; iters=15; lambda=1.1)'), 200) for i, n in enumerate(ns)])
    plt.plot(R, data[:,0], label='Decimation')
    data = np.array([run(oparse(f'(difb; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); t=1.0; delta=0.1; amp_iters=15; lambda=1.1)'), 80) for i, n in enumerate(ns)])
    plt.plot(R, data[:,0], label='B diffusion')
    data = np.array([run(oparse(f'(difab; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); t=1.0; delta=0.1; amp_iters=15; lambda=1.1)'), 80) for i, n in enumerate(ns)])
    plt.plot(R, data[:,0], label='Ab diffusion')
    # data = np.array([run(oparse(f'(difm; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); t=1.0; delta=0.1; amp_iters=15; lambda=1.0)'), 30) for i, n in enumerate(ns)])
    # plt.plot(R, data[:,0], label='Ab diffusion + new terms')
    
    # data = np.array([run(oparse(f'(difab; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); t=1.0; delta=0.1; amp_iters=10; lambda=1.1)'), 8) for i, n in enumerate(ns)])
    # plt.plot(R, data[:,0], label='Ab diffusion 2')
    plt.ylim(0, 1.0)
    plt.xlim(0.0, 1.5)
    plt.xlabel('Rate (nats/sample)')
    plt.ylabel('Distortion $||y - A\\hat{\\beta}||^2/n$')
    plt.grid()
    plt.legend()
    plt.show()

def main():
    run_tests()
    # run_plots()

if __name__ == "__main__":
    print("Loaded!")
    dbread()
    try:
        main()
    except Exception as e:
        dbwrite()
        print('Saved from exception')
        raise e
    dbwrite()

