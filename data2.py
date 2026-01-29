import numpy as np
import matplotlib.pyplot as plt
import sys
from codes2 import *
import os.path

METHOD_GREEDY = 0
METHOD_AMP = 1
METHOD_DIF = 2
METHOD_DIFAB = 3

COL_ChanCap = 0
COL_M = 1
COL_L = 2
COL_R = 3
COL_method = 4
COL_PA_strategy = 5
COL_PA_f1 = 6
COL_PA_f2 = 7
COL_dif_totalt = 8
COL_dif_delta = 9
COL_amp_lamda = 10
COL_amp_iters = 11
COL_numsamples = 12
COL_D = 13
COL_Dstd = 14
COL_u = 15
COL_pu = 16
TOTAL_COLS = 17

difdata = np.zeros((0, TOTAL_COLS))

def do_run(M: int, L: int, R: float, chancap: float, method: int, 
    pa_strategy: int, pa_f1: float, pa_f2: float, 
    dif_totalt: float, dif_delta: float, 
    amp_lamda: float, amp_iters: int, num_samples: int):

    code = SparseRegressionCode(M=M, L=L, R=R)
    pa = None
    if pa_strategy == PowerAlloc.MODIFIED:
        pa = PowerAlloc(code, pa_strategy, chan=Channel(C=code.R), a=pa_f1, f=pa_f2)
    elif pa_strategy == PowerAlloc.ITERATIVE:
        pa = PowerAlloc(code, pa_strategy, chan=Channel(C=code.R), gamma=pa_f1)
    else:
        pa = PowerAlloc(code, pa_strategy, chan=Channel(C=code.R))
    
    Ds = np.zeros(num_samples)
    us = np.zeros(num_samples)
    pus = np.zeros(num_samples)
    valid_trials = num_samples
    for trial in range(num_samples):
        encoder = None
        if method == METHOD_GREEDY:
            encoder = GreedyEncoder(code, pa)
        elif method == METHOD_AMP:
            encoder = AMPEncoder(code, pa, Channel(C=code.R), iters=amp_iters, lamda=amp_lamda)
        elif method == METHOD_DIF:
            encoder = DiffusionEncoder(code, pa, totalt=dif_totalt, deltat=dif_delta, amp_iters=amp_iters, amp_lamda=amp_lamda)
        elif method == METHOD_DIFAB:
            encoder = ABDiffusionEncoder(code, pa, totalt=dif_totalt, deltat=dif_delta, amp_iters=amp_iters, amp_lamda=amp_lamda)
        else:
            raise Exception("Method not yet implemented")
        y = code.generate_source_y()
        if chancap > 0:
            y = code.A @ pa.dequantize(code.generate_betavals())
            D = Channel(C=chancap*code.R).D
            y += np.random.randn(code.n)*np.sqrt(D/(1-D))

        _, D, u, pu = encoder.encodeu(y)
        # if D > 2 or D < 0:
        #     print(f'  Got distortion D={D}')
        #     valid_trials -= 1
        # else:
        Ds[trial] = D
        us[trial] = u
        pus[trial] = pu
    if valid_trials > 1:
        Dm = Ds.sum() / valid_trials
        Dstd = np.sum((Ds-Dm)**2) / (valid_trials-1)
        return valid_trials, Dm, Dstd, us.sum()/valid_trials, pus.sum()/valid_trials
    else:
        return 0, 0, 0, 0, 0

def recompute_stds_of_run(n1, D1, S1, u1, p1, n2, D2, S2, u2, p2):
    n3 = n1+n2
    D3 = (n1*D1 + n2*D2)/n3
    u3 = (n1*u1 + n2*u2)/n3
    p3 = (n1*p1 + n2*p2)/n3
    ss1 = (n1-1)*S1**2
    ss2 = (n2-1)*S2**2
    ss3 = ss1 + ss2 + n1*n2/n3*(D1-D2)**2
    S3 = np.sqrt(ss3/(n3-1))
    return D3, S3, u3, p3

def pa_str(strategy, f1, f2):
    if strategy == PowerAlloc.FLAT:
        return 'flat'
    elif strategy == PowerAlloc.GREEDY:
        return 'greedy'
    elif strategy == PowerAlloc.IDEAL:
        return 'ideal'
    elif strategy == PowerAlloc.MODIFIED:
        return f'(mod a={f1:.2f} f={f2:.2f})'
    elif strategy == PowerAlloc.ITERATIVE:
        return f'(iter gamma={f1:.2f})'
    else:
        return '???'

def request_run(M: int, L: int, R: float, chancap: float, method: int, 
    pa_strategy: int, pa_f1: float, pa_f2: float, 
    dif_totalt: float, dif_delta: float, 
    amp_lamda: float, amp_iters: int, num_samples: int, force=False):

    global difdata

    print(f"Getting {['greedy', 'AMP', 'diffusion-b', "diffusion-Ab"][method]} on M={M}, L={L}, R={R:.3f}, PA={pa_str(pa_strategy, pa_f1, pa_f2)}", end='')
    if method == METHOD_DIF or method == METHOD_DIFAB: print(f', totalt={dif_totalt:.2f}, delta={dif_delta:.3f}', end='')
    if amp_iters != 15 and amp_iters != 0: print(f', iters={amp_iters}', end='')
    if amp_lamda != 1 and amp_lamda != 0: print(f', lamda={amp_lamda:.3f}', end='')
    print()

    # find the row
    row = np.array([
        chancap, M, L, R, method, pa_strategy, pa_f1, pa_f2, 
        dif_totalt, dif_delta, amp_lamda, amp_iters,
        0, 0, 0, 0, 0
    ])
    query_index = -1
    if len(difdata) != 0:
        query = (
            np.isclose(difdata[:, COL_ChanCap], chancap, rtol=1e-2) &
            (difdata[:, COL_M] == M) &
            (difdata[:, COL_L] == L) &
            np.isclose(difdata[:, COL_R], R, rtol=1e-2) &
            (difdata[:, COL_method] == method) &
            (difdata[:, COL_PA_strategy] == pa_strategy) &
            np.isclose(difdata[:, COL_PA_f1], pa_f1, rtol=1e-4) &
            np.isclose(difdata[:, COL_PA_f2], pa_f2, rtol=1e-4) &
            np.isclose(difdata[:, COL_amp_lamda], amp_lamda, rtol=1e-4) &
            (difdata[:, COL_amp_iters] == amp_iters) &
            np.isclose(difdata[:, COL_dif_delta], dif_delta, rtol=1e-4) &
            np.isclose(difdata[:, COL_dif_totalt], dif_totalt, rtol=1e-4)
        )
        result = difdata[query, :]
        if len(result) != 0:
            row = result[0,:]
            query_index = np.argmax(query)
    target_samples = num_samples
    if force: target_samples += row[COL_numsamples]

    # compute the run
    if target_samples > row[COL_numsamples]:
        extra_samples = int(target_samples-row[COL_numsamples])
        print(f'  -> Running {extra_samples} trials')
        reached_samples, D, Dstd, u, pu = do_run(M, L, R, chancap, method, pa_strategy, pa_f1, pa_f2, dif_totalt, dif_delta, amp_lamda, amp_iters, extra_samples)
        new_D, new_Dstd, new_u, new_pu = recompute_stds_of_run(
            row[COL_numsamples], row[COL_D], row[COL_Dstd], row[COL_u], row[COL_pu],
            extra_samples, D, Dstd, u, pu
        )
        if reached_samples != extra_samples:
            print(f'  -> Valid trials {reached_samples}/{extra_samples}')
        row[COL_D] = new_D; row[COL_Dstd] = new_Dstd
        row[COL_u] = new_u; row[COL_pu] = new_pu
        row[COL_numsamples] += reached_samples

    # insert back into the array
    if query_index == -1:
        if len(difdata) == 0:
            difdata = np.array([row])
        else:
            difdata = np.vstack([difdata, row])
    else:
        difdata[query_index, :] = row
    return row[COL_D], row[COL_Dstd], row[COL_u], row[COL_pu]

# def plot_curve(M, L, Rs, method, pa_strategy, pa_f1, pa_f2, dif_totalt, dif_delta, amp_lamda, amp_iters, num_trials, fmt, **kwargs):
#     data = np.array([
#         request_run(M, L, R, method, pa_strategy, pa_f1, pa_f2, dif_totalt, dif_delta, amp_lamda, amp_iters, num_trials) for R in Rs
#     ])
#     plt.plot(Rs, data[:, 0], fmt, **kwargs)

def plot_curve(Rs, method, chancap=-1, M=32, L=128,
    pa=PowerAlloc.MODIFIED, a=0.85, f=0.7,
    time=1.0, delta=0.1, lamda=1, iters=15, 
    trials=20, fmt='-o', **kwargs):
    data = np.array([
        request_run(M, L, R, chancap, method, pa, a, f, time, delta, lamda, iters, trials) for R in Rs
    ])
    plt.plot(Rs, data[:, 0], fmt, **kwargs)


def plot_rd_empty():

    Rs = np.arange(0, 2.05, 0.01)
    plt.plot(Rs, 2**(-2*Rs), linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (bits/value)')

    plt.grid()
    plt.ylim(0, 1.2)
    plt.xlim(0, 2)
    plt.show()

def plot_rd_planted(chancap):

    Rs = np.arange(0.3, 1.4, 0.05)

    # greedy
    plot_curve(Rs, METHOD_GREEDY, pa=PowerAlloc.GREEDY, trials=100, fmt='--', label='Greedy', color='gray', alpha=0.8)
    plot_curve(Rs, METHOD_AMP,    chancap, trials=20, lamda=1.1, label='AMP', color='orange')
    plot_curve(Rs, METHOD_DIF,    chancap, trials=20, lamda=1.1, fmt='-s', label='Diffusion, $\\beta$ side channel', color='purple')
    plot_curve(Rs, METHOD_DIFAB,  chancap, trials=20, lamda=1.1, fmt='-D', label='Diffusion, $A\\beta$ side-channel', color='blue')
    plt.plot(Rs, np.exp(-2*Rs), label='$D^\\star(R)$', linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (nats/value)')
    plt.title(f'M=32, L=128, planted C={chancap}R, decimation')
    plt.ylim(0)
    plt.grid(); plt.legend()
    plt.show()

    plot_curve(Rs, METHOD_GREEDY, pa=PowerAlloc.GREEDY, trials=100, fmt='--', label='Greedy', color='gray', alpha=0.8)
    plot_curve(Rs, METHOD_AMP,   chancap, trials=20, label='AMP', color='orange')
    plot_curve(Rs, METHOD_DIF,   chancap, trials=20, fmt='-s', label='Diffusion, $\\beta$ side channel', color='purple')
    plot_curve(Rs, METHOD_DIFAB, chancap, trials=20, fmt='-D', label='Diffusion, $A\\beta$ side-channel', color='blue')
    plt.plot(Rs, np.exp(-2*Rs), label='$D^\\star(R)$', linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (nats/value)')
    plt.title(f'M=32, L=128, planted C={chancap}R, no decimation')
    plt.ylim(0)
    plt.grid(); plt.legend()
    plt.show()



def plot_rd_greedy():

    Rs = np.arange(0.3, 1.4, 0.05)

    # greedy
    # plot_curve(Rs, METHOD_GREEDY, pa=PowerAlloc.GREEDY, trials=100, fmt='--', label='Greedy', color='gray', alpha=0.8)

    plot_curve(Rs, METHOD_AMP, trials=60, lamda=1.1, fmt='-', label='Decimation', color='orange')
    # plot_curve(Rs, METHOD_AMP, trials=60, label='Decimation', color='orange')
    plot_curve(Rs, METHOD_DIF, trials=60, lamda=1.1, fmt='-', label='Diffusion, $\\beta$ side channel', color='purple')
    plot_curve(Rs, METHOD_DIFAB, trials=60, lamda=1.1, fmt='-', label='Diffusion, $A\\beta$ side-channel', color='blue')
    R2 = np.arange(0, 1.5, 0.02)
    plt.plot(R2, np.exp(-2*R2), label='$D^\\star(R)$', linewidth=2, color='black')
    plt.ylabel('Distortion $||y-A\\hat{\\beta}||^2/n$')
    plt.xlabel('Rate (nats/sample)')
    # plt.title('M=32, L=128')
    plt.ylim(0, 1)
    plt.xlim(0, 1.5)
    plt.grid(); plt.legend()
    plt.show()

    plot_curve(Rs, METHOD_AMP, trials=80, label='AMP', color='orange')
    plot_curve(Rs, METHOD_DIF, trials=80, fmt='-s', label='Diffusion, $\\beta$ side channel', color='purple')
    plot_curve(Rs, METHOD_DIFAB, trials=80, fmt='-D', label='Diffusion, $A\\beta$ side-channel', color='blue')
    plt.plot(Rs, np.exp(-2*Rs), label='$D^\\star(R)$', linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (nats/value)')
    plt.title('M=32, L=128')
    plt.ylim(0)
    plt.grid(); plt.legend()
    plt.show()

    plot_curve(Rs, METHOD_GREEDY, pa=PowerAlloc.GREEDY, trials=100, fmt='--', label='Greedy', color='gray', alpha=0.6)
    plot_curve(Rs, METHOD_AMP, trials=20, lamda=1.1, label='Decimation', alpha=0.6, color='orange')
    plot_curve(Rs, METHOD_DIF, trials=20, lamda=1.1, delta=0.02, fmt='-s', label='Diffusion, $\\delta = 0.02$', color='blue')
    plot_curve(Rs, METHOD_DIF, trials=20, lamda=1.1, delta=0.1, fmt='-s', label='Diffusion, $\\delta = 0.1$', color='purple')
    plot_curve(Rs, METHOD_DIF, trials=20, lamda=1.1, delta=0.5, fmt='-s', label='Diffusion, $\\delta = 0.5$', color='red')
    plt.plot(Rs, np.exp(-2*Rs), label='$D^\\star(R)$', linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (nats/value)')
    plt.title('M=32, L=128, Effect of $\\delta$')
    plt.ylim(0)
    plt.grid(); plt.legend()
    plt.show()

    plot_curve(Rs, METHOD_GREEDY, pa=PowerAlloc.GREEDY, trials=100, fmt='--', label='Greedy', color='gray', alpha=0.6)
    plot_curve(Rs, METHOD_AMP, trials=20, lamda=1.1, label='Decimation', alpha=0.6, color='orange')
    plot_curve(Rs, METHOD_DIF, trials=20, lamda=1.1, time=0.2, fmt='-s', label='Diffusion, $\\sum \\delta_k = 0.2$', color='red')
    plot_curve(Rs, METHOD_DIF, trials=20, lamda=1.1, time=1.0, fmt='-s', label='Diffusion, $\\sum \\delta_k = 1.0$', color='blue')
    plot_curve(Rs, METHOD_DIF, trials=20, lamda=1.1, time=4.0, fmt='-s', label='Diffusion, $\\sum \\delta_k = 4.0$', color='purple')
    plt.plot(Rs, np.exp(-2*Rs), label='$D^\\star(R)$', linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (nats/value)')
    plt.title('M=32, L=128, Effect of $\\sum \\delta_k$')
    plt.ylim(0)
    plt.grid(); plt.legend()
    plt.show()

    # plot_curve(
    #     32, 128, Rs, METHOD_AMP,
    #     PowerAlloc.MODIFIED, 0.9, 0.8,
    #     0, 0,
    #     1, 15,
    #     200, '-o',
    #     label='AMP', color='orange'
    # )

    # plot_curve(
    #     32, 128, Rs, METHOD_AMP,
    #     PowerAlloc.MODIFIED, 0.8, 0.6,
    #     0, 0,
    #     1, 15,
    #     50, '-o',
    #     label='AMP', color='orange'
    # )

    # plot_curve(
    #     32, 128, Rs, METHOD_AMP,
    #     PowerAlloc.MODIFIED, 0.8, 0.6,
    #     1, 0,
    #     1, 15,
    #     20, '-o',
    #     label='new AMP'
    # )

    # plot_curve(
    #     32, 128, Rs, METHOD_DIFAB,
    #     PowerAlloc.MODIFIED, 0.8, 0.6,
    #     1.0, 0.1,
    #     1.0, 15,
    #     20, '-D',
    #     label='Difusion', color='blue'
    # )

    # plot_curve(
    #     32, 128, Rs, METHOD_DIF,
    #     PowerAlloc.MODIFIED, 0.8, 0.6,
    #     1.05, 0.1,
    #     1.0, 15,
    #     10, '-D',
    #     label='Difusion beta', color='blue'
    # )

    # plot_curve(
    #     32, 128, Rs, METHOD_AMP,
    #     PowerAlloc.MODIFIED, 0.8, 0.6,
    #     0, 0,
    #     1.1, 15,
    #     50, '-o',
    #     label='Decimation', color='orange'
    # )

    # plot_curve(
    #     32, 128, Rs, METHOD_DIFAB,
    #     PowerAlloc.MODIFIED, 0.8, 0.7,
    #     1.0, 0.1,
    #     1.1, 15,
    #     20, '-D',
    #     label='Difusion + Decimation', color='purple'
    # )


if __name__ == "__main__":

    found_data = True
    try:
        difdata = np.loadtxt('difdata2.csv', delimiter=',')
    except Exception:
        found_data = False
        print('Could not find difdata2.csv')

    try:

        plot_rd_greedy()
        # plot_rd_planted(1.0)
        # plot_rd_planted(1.3)


    except Exception as e:
        np.savetxt("difdata2.csv", difdata, delimiter=",", fmt=[
            '%.5f', '%d', '%d', '%.5f', '%d', '%d', '%.5f', '%.5f', '%.5f', '%.5f', '%.5f', '%d', '%d', '%f', '%f', '%f', '%f'])
        raise e

    # plot_rd()
    np.savetxt("difdata2.csv", difdata, delimiter=",", fmt=[
            '%.5f', '%d', '%d', '%.5f', '%d', '%d', '%.5f', '%.5f', '%.5f', '%.5f', '%.5f', '%d', '%d', '%f', '%f', '%f', '%f'])
        # M, L, R, method, PA, PA_f1, PA_f2, dif_totalt, dif_delta, amp_lambda, amp_iters, num_samples, D, Dstd, u, pu



