import numpy as np
import matplotlib.pyplot as plt
import sys
from codes1 import SparseRegressionCode, Channel
import os.path

# difdata.csv
# columns: M, L, n, R, method, PA, PA_f1, PA_f2, dif_totalt, dif_delta, lambda, num_samples, D, Dstd, u, pu
# method can be:
#   0 = greedy
#   1 = 1 AMP iteration
#   2 = diffusion with AMP
#   3 = decimation
#   4 = diffusion with decimation AMP
# PA (power allocation) can be:
#   0 = flat
#   1 = ideal
#   2 = modified/flattened with a = PA_f1, f = PA_f2
#   3 = iterative (from that paper) with gamma = PA_f2  

METHOD_GREEDY = 0
METHOD_AMP = 1
METHOD_DIF = 2

PA_FLAT = 0
PA_IDEAL = 1
PA_MODIFIED = 2
PA_ITERATIVE = 3
PA_GREEDY = 4

GM_SOURCE = 0
GM_PLANTED = 1

COL_GenMethod = 0
COL_M = 1
COL_L = 2
COL_R = 3
COL_method = 4
COL_PA = 5
COL_PA_f1 = 6
COL_PA_f2 = 7
COL_dif_totalt = 8
COL_dif_delta = 9
COL_lamda = 10
COL_numsamples = 11
COL_D = 12
COL_Dstd = 13
COL_u = 14
COL_pu = 15
TOTAL_COLS = 15

difdata = np.zeros((0, TOTAL_COLS))

def do_run(M, L, R, method, power_allocation, dif_totalt, dif_delta, lamda, num_samples):
    code = SparseRegressionCode(M=M, L=L, R=R)
    if power_allocation[0] == PA_FLAT:
        code.flat_power_alloc()
    elif power_allocation[0] == PA_IDEAL:
        code.ideal_power_alloc()
    elif power_allocation[0] == PA_MODIFIED:
        code.modified_power_alloc(power_allocation[1], power_allocation[2])
    elif power_allocation[0] == PA_ITERATIVE:
        code.iterative_power_alloc(power_allocation[1], power_allocation[2]*R)
    elif power_allocation[0] == PA_GREEDY:
        code.greedy_power_alloc()
    code.lamda = lamda
    
    Ds = np.zeros(num_samples)
    us = np.zeros(num_samples)
    pus = np.zeros(num_samples)
    for trial in range(num_samples):
        y = code.generate_y()
        if method == METHOD_GREEDY:
            betavals = code.greedy_encode(y)
            Ds[trial] = np.mean((y - code.decode(betavals))**2)
            us[trial] = 0
            pus[trial] = 0
        elif method == METHOD_AMP:
            channel = Channel(C=code.R)
            beta = channel.amp(code, y)
            betavals = code.betavals_from_beta(beta)
            Ds[trial] = np.mean((y - code.decode(betavals))**2)
            us[trial] = code.beta_uncertainty(beta)
            pus[trial] = np.sum((code.beta_from_betavals(betavals)-beta)**2)/code.n
        elif method == METHOD_DIF:
            betavals, u, pu = code.encode_u(y, total_delta=dif_totalt, delta_i=dif_delta)
            Ds[trial] = np.mean((y - code.decode(betavals))**2)
            us[trial] = u
            pus[trial] = pu

    return Ds.mean(), np.std(Ds, ddof=1) if num_samples > 1 else 0, us.mean(), pus.mean()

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

def pa_str(pa):
    if pa[0] == PA_FLAT:
        return 'flat'
    elif pa[0] == PA_GREEDY:
        return 'greedy'
    elif pa[0] == PA_IDEAL:
        return 'ideal'
    elif pa[0] == PA_MODIFIED:
        return f'(mod a={pa[1]:.2f} f={pa[2]:.2f})'
    elif pa[0] == PA_ITERATIVE:
        return f'(iter gamma={pa[2]:.2f})'

def request_run(M, L, R, method, power_allocation, dif_totalt, dif_delta, lamda, num_samples, force=False):
    global difdata
    if isinstance(power_allocation, int):
        power_allocation = (power_allocation, 0, 0)
    elif len(power_allocation) == 2:
        power_allocation = (power_allocation[0], power_allocation[1], 0)
    print(f"Getting {['greedy', 'AMP', 'diffusion'][method]} on M={M}, L={L}, R={R:.3f}, PA={pa_str(power_allocation)}", end='')
    if dif_totalt != 0: print(f', totalt={dif_totalt:.2f}, delta={dif_delta:.3f}', end='')
    if lamda != 1: print(f', lamda={lamda:.3f}', end='')
    print()

    # find the row
    row = np.array([
        M, L, R, method, power_allocation[0], power_allocation[1], power_allocation[2], 
        dif_totalt, dif_delta, lamda, 0, 0, 0, 0, 0
    ])
    query_index = -1
    if len(difdata) != 0:
        query = (
            (difdata[:, COL_M] == M) &
            (difdata[:, COL_L] == L) &
            np.isclose(difdata[:, COL_R], R, rtol=1e-2) &
            (difdata[:, COL_method] == method) &
            (difdata[:, COL_PA] == power_allocation[0]) &
            np.isclose(difdata[:, COL_PA_f1], power_allocation[1], rtol=1e-4) &
            np.isclose(difdata[:, COL_PA_f2], power_allocation[2], rtol=1e-4) &
            np.isclose(difdata[:, COL_dif_delta], dif_delta, rtol=1e-4) &
            np.isclose(difdata[:, COL_dif_totalt], dif_totalt, rtol=1e-4) &
            np.isclose(difdata[:, COL_lamda], lamda, rtol=1e-4)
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
        D, Dstd, u, pu = do_run(M, L, R, method, power_allocation, dif_totalt, dif_delta, lamda, extra_samples)
        new_D, new_Dstd, new_u, new_pu = recompute_stds_of_run(
            row[COL_numsamples], row[COL_D], row[COL_Dstd], row[COL_u], row[COL_pu],
            extra_samples, D, Dstd, u, pu
        )
        row[COL_D] = new_D; row[COL_Dstd] = new_Dstd
        row[COL_u] = new_u; row[COL_pu] = new_pu
        row[COL_numsamples] = target_samples

    # insert back into the array
    if query_index == -1:
        if len(difdata) == 0:
            difdata = np.array([row])
        else:
            difdata = np.vstack([difdata, row])
    else:
        difdata[query_index, :] = row
    return row[COL_D], row[COL_Dstd], row[COL_u], row[COL_pu]
    # row = row[0,:]
    # if row[COL_numsamples] >= num_samples:
    #     return row
    # # not enough samples, generate
    # query_index = np.argmax(query)
    # extra_samples = int(num_samples-row[COL_numsamples])
    # D, Dstd, u, pu = do_run(M, L, R, method, power_allocation, dif_totalt, dif_delta, lamda, extra_samples)
    # new_D, new_Dstd, new_u, new_pu = recompute_stds_of_run(
    #     row[COL_numsamples], row[COL_D], row[COL_Dstd], row[COL_u], row[COL_pu],
    #     extra_samples, D, Dstd, u, pu
    # )
    # difdata[query_index, :] = np.array([
    #     M, L, R, method, power_allocation[0], power_allocation[1], power_allocation[2], 
    #     dif_totalt, dif_delta, lamda, num_samples, 
    #     new_D, new_Dstd, new_u, new_pu
    # ])
    # row = newrow
    # return row[COL_D], row[COL_Dstd], row[COL_u], row[COL_pu]

def plot_rd_empty():

    Rs = np.arange(0, 2.05, 0.01)
    plt.plot(Rs, 2**(-2*Rs), linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (bits/value)')

    plt.grid()
    plt.ylim(0, 1.2)
    plt.xlim(0, 2)
    plt.show()

def plot_rd_greedy():

    Rs = np.arange(0.3, 1.5, 0.05)
    # greedy = np.array([
    #     request_run(32, 128, R, METHOD_GREEDY, PA_GREEDY, 0, 0, 1, 400) for R in Rs
    # ])
    # plt.plot(Rs/np.log(2), greedy[:, 0], '-s', label='Greedy', color='gray')

    # nodif = np.array([
    #     request_run(32, 128, R, METHOD_AMP, (PA_MODIFIED, 0.8, 0.5), 0, 0, 1, 200) for R in Rs
    # ])
    # plt.plot(Rs/np.log(2), nodif[:, 0], '-o', label='AMP', color='orange')

    decimation = np.array([
        request_run(32, 128, R, METHOD_AMP, (PA_MODIFIED, 0.85, 0.75), 0, 0, 1.1, 100) for R in Rs
    ])
    plt.plot(Rs/np.log(2), decimation[:, 0], '-o', label='AMP', color='orange')

    diffusion = np.array([
        request_run(32, 128, R, METHOD_DIF, (PA_MODIFIED, 0.85, 0.75), 0.6, 0.05, 1.1, 80) for R in Rs
    ])
    plt.plot(Rs/np.log(2), diffusion[:, 0], '-o', label='Diffusion', color='blue')

    Rs = np.arange(0.3, 1.51, 0.01)
    plt.plot(Rs/np.log(2), np.exp(-2*Rs), label='$D^\\star(R)$', linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (bits/value)')
    plt.title('M=32, L=128')
    plt.ylim(0)
    plt.grid(); plt.legend()
    plt.show()


def plot_rd():

    Rs = np.arange(0.3, 1.5, 0.05)
    greedy = np.array([
        request_run(32, 128, R, METHOD_GREEDY, PA_GREEDY, 0, 0, 1, 200) for R in Rs
    ])
    plt.plot(Rs, greedy[:, 0], '-s', label='Greedy', color='gray')

    # decimation = np.array([
    #     request_run(32, 128, R, METHOD_AMP, (PA_ITERATIVE, 1.1, 0.8), 0, 0, 1.1, 100) for R in Rs
    # ])
    # plt.plot(Rs, decimation[:, 0], '-d', label='Decimation $\\lambda = 1.1$, $\\gamma = 0.8R$')

    nodif = np.array([
        request_run(32, 128, R, METHOD_AMP, (PA_MODIFIED, 0.8, 0.5), 0, 0, 1, 100) for R in Rs
    ])
    plt.plot(Rs, nodif[:, 0], '-v', label='No diffusion')

    # diffusion = np.array([
    #     request_run(32, 128, R, METHOD_DIF, (PA_MODIFIED, 0.85, 0.6), 0.6, 0.05, 1, 40) for R in Rs
    # ])
    # plt.plot(Rs, diffusion[:, 0], '-^', label='Diffusion $\\sum \\delta$ = 0.6, $\\delta$ = 0.05, p.a. $a = 0.85$, $f = 0.6$')

    # combined = np.array([
    #     request_run(32, 128, R, METHOD_DIF, (PA_ITERATIVE, 1.1, 0.8), 0.6, 0.05, 1.1, 100) for R in Rs
    # ])
    # plt.plot(Rs, combined[:, 0], '-o', label='Decimation + Diffusion') 

    # uncombined = np.array([
    #     request_run(32, 128, R, METHOD_DIF, (PA_ITERATIVE, 1.1, 0.8), 0.6, 0.05, 1, 20) for R in Rs
    # ])
    # plt.plot(Rs, uncombined[:, 0], '-o', label='Diffusion iterative p.a.')

    # diffusion = np.array([
    #     request_run(32, 128, R, METHOD_DIF, (PA_MODIFIED, 0.85, 0.6), 0.6, 0.05, 1, 80) for R in Rs
    # ])
    # plt.plot(Rs, diffusion[:, 0], '-^', label='Diffusion flattened p.a. $a = 0.85$, $f = 0.6$')

    # diffusion = np.array([
    #     request_run(32, 128, R, METHOD_DIF, (PA_IDEAL, 0, 0), 0.6, 0.05, 1, 80) for R in Rs
    # ])
    # plt.plot(Rs, diffusion[:, 0], '-^', label='Diffusion ideal p.a.')

    # uncombined = np.array([
    #     request_run(32, 128, R, METHOD_DIF, (PA_FLAT, 0, 0), 0.6, 0.05, 1, 80) for R in Rs
    # ])
    # plt.plot(Rs, uncombined[:, 0], '-o', label='Diffusion flat p.a.') 

    plt.plot(Rs, np.exp(-2*Rs), label='Source limit', linewidth=2, color='black')
    plt.ylabel('Distortion')
    plt.xlabel('Rate (nats/value)')
    plt.title('M=32, L=128')
    plt.grid(); plt.legend()
    plt.show()

if __name__ == "__main__":

    found_data = True
    try:
        difdata = np.loadtxt('difdata1.csv', delimiter=',')
    except Exception:
        found_data = False
        print('Could not find difdata1.csv')

    plot_rd_greedy()
    # plot_rd()

    savetxt = True
    if not found_data:
        i = input("difdata1.csv not found. Write to file?")
        savetxt = len(i) > 0 and (i[0] == 'y' or i[0] == 'Y')
    if savetxt:
        np.savetxt("difdata1.csv", difdata, delimiter=",", fmt=[
            '%d', '%d', '%.5f', '%d', '%d', '%.5f', '%.5f', '%.5f', '%.5f', '%.5f', '%d', '%f', '%f', '%f', '%f'])
    # M, L, R, method, PA, PA_f1, PA_f2, dif_totalt, dif_delta, lambda, num_samples, D, Dstd, u, pu


