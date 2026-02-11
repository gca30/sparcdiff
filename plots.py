import numpy as np
import matplotlib.pyplot as plt
import math
from codes import *
from store import *

def plot_rd(max_r=1.5):
    R = np.arange(0, max_r, 0.01)
    D = np.exp(-2*R)
    plt.plot(R, D, color='black', linewidth=2, label='$D^\\star(R)$')

def plot_show(max_r=1.5):
    plt.ylim(0, 1.0)
    plt.xlim(0.0, max_r)
    plt.xlabel('Rate (nats/sample)')
    plt.ylabel('Distortion $||y - A\\hat{\\beta}||^2/n$')
    plt.grid()
    plt.legend()
    plt.show()

def smooth(x):
    nx = np.convolve(np.array(x), np.array([0.2, 0.6, 0.2]), mode='valid')
    return np.concatenate(([x[0]], nx, [x[-1]]))

def run_all_plots():
    plot_rd(1.5)
    M = 32; L = 128
    R = np.arange(0.2, 1.5, 0.025)
    ns = np.astype(L*math.log(M)/R, np.int32)
    factors = rate_to_factor(R)
    plt.plot(R, smooth([rund(f'(greedy; code=(M={M}; L={L}; n={n}; pa=greedy))', 200) for n in ns]),  '--', color='gray', label='Greedy')
    plt.plot(R, smooth([rund(f'(amp; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); factor={factor}; iters=15; lambda=1.0)', 200) for n, factor in zip(ns, factors)]), label='AMP')
    plt.plot(R, smooth([rund(f'(amp; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); factor={factor}; iters=15; lambda=1.1)', 200) for n, factor in zip(ns, factors)]), label='Decimation')
    plt.plot(R, [rund(f'(dif0; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.0; delta=0.1; lambda=1.0)', 30) for n in ns], label='Dumb Diffusion')
    plt.plot(R, smooth([rund(f'(dif0; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.0; delta=0.1; lambda=1.1)', 100) for n in ns]), label='Diffusion (no correction)')
    data = np.array([runds(f'(dif0; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.5; delta=0.05; lambda=1.1)', 30) for n in ns])
    plt.errorbar(R, data[:,0], data[:,1], label='Longer dumb diffusion + Decimation')
    plt.plot(R, [rund(f'(difa; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.0; delta=0.1; lambda=1.0)', 20) for n in ns], label='Ab Diffusion')
    plt.plot(R, [rund(f'(difa; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.5; delta=0.05; lambda=1.0)', 20) for n in ns], label='Longer Ab Diffusion')
    plt.plot(R, smooth([rund(f'(difa; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.0; delta=0.1; lambda=1.1)', 100) for n in ns]), label='Diffusion ($A\\beta$ side channel)')
    plt.plot(R, [rund(f'(difb; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.0; delta=0.1; lambda=1.0)', 20) for n in ns], label='Longer B diffusion')
    plt.plot(R, [rund(f'(difb; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.0; delta=0.1; lambda=1.1)', 20) for n in ns], label='Longer B diffusion + Decimation')
    plt.plot(R, smooth([rund(f'(difb; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=10; t=0.6; delta=0.1; lambda=1.1)', 100) for n in ns]), label='Diffusion ($\\beta side channel$)')
    plot_show(1.5)

def run_nice_plots():
    M = 32; L = 128
    R = np.arange(0.2, 1.5, 0.025)
    ns = np.astype(L*math.log(M)/R, np.int32)
    factors = rate_to_factor(R)

    def plot_greedy(): 
        plt.plot(R, smooth([rund(f'(greedy; code=(M={M}; L={L}; n={n}; pa=greedy))', 200) for n in ns]),  '--', color='gray', label='Greedy')
    def plot_amp():
        plt.plot(R, smooth([rund(f'(amp; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); factor={factor}; iters=15; lambda=1.0)', 400) for n, factor in zip(ns, factors)]), color='orange', label='AMP')
    def plot_decimation():
        plt.plot(R, smooth([rund(f'(amp; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); factor={factor}; iters=15; lambda=1.1)', 400) for n, factor in zip(ns, factors)]), color='red', label='Decimation')
    def plot_diffusion_Ab(extra_title=False):
        plt.plot(R, 
            smooth([rund(f'(difa; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=15; t=1.0; delta=0.1; lambda=1.1)', 200) for n in ns]), 
            color='mediumblue', label='Diffusion ($A\\beta$ side channel)' if extra_title else 'Diffusion')
    def plot_diffusion_b(extra_title=False):
        plt.plot(R, 
            smooth([rund(f'(difb; code=(M={M}; L={L}; n={n}; pa=(mod; a=0.85; f=0.7)); amp_iters=10; t=0.6; delta=0.1; lambda=1.1)', 200) for n in ns]), 
            color='darkviolet', label='Diffusion ($\\beta$ side channel)' if extra_title else 'Diffusion')
    def plot_show(filename):
        plt.ylim(0, 1.0)
        plt.xlim(0.0, 1.5)
        plt.xlabel('Rate (nats/sample)')
        plt.ylabel('Distortion $||y - A\\hat{\\beta}||^2/n$')
        plt.grid(which='both')
        plt.title('Sparse Regression Code Performance, M=32, L=128')
        plt.legend()
        plt.savefig(filename, dpi=200)
        plt.clf()
        print('Plot saved to', filename)

    plot_rd()
    plot_greedy()
    plot_show('images/sequence_10_greedy.png')

    plot_rd()
    plot_greedy()
    plot_amp()
    plot_show('images/sequence_20_amp.png')

    plot_rd()
    plot_greedy()
    plot_amp()
    plot_decimation()
    plot_show('images/sequence_30_decimation.png')

    plot_rd()
    plot_greedy()
    plot_decimation()
    plot_diffusion_Ab(True)
    plot_show('images/sequence_35_diffusion_ab.png')

    plot_rd()
    plot_greedy()
    plot_decimation()
    plot_diffusion_b()
    plot_show('images/sequence_40_diffusion.png')

    plot_rd()
    plot_greedy()
    plot_decimation()
    plot_diffusion_Ab(True)
    plot_diffusion_b(True)
    plot_show('images/sequence_45_diffusion_ab_b.png')

def main():
    run_all_plots()
    run_nice_plots()

if __name__ == "__main__":
    run_main(main)

