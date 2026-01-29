import numpy as np
import scipy as sc
from math import log, sqrt, exp
import sys
import matplotlib.pyplot as plt

# Notation:
#   design matrix    A        - an nxML matrix, A_{ij} ~ N(0, 1/n), L sections of M columns each
#   power allocation Pl       - an L vector, with the sum P
#   codeword         beta     - an ML vector with beta_{lM:(l+1)M} having one non-zero element of value sqrt(nP_l)
#   codeword         betavals - is an L vector of integers indicating the offset in the section of beta of the non-zero element 
# Formulas:
#   aspect ratio alpha = n/N
#   rate         R     = L*log(M)/n
#   capacity     C     = 1/2*log(1+t)
#   SNR          t     = P/sigma^2

class CodeException(Exception):
    pass

class Channel:

    def __init__(self, C=None, snr=None, sigma=None, P=None, D=None):
        while True:
            if C is not None and snr is None: snr = exp(2*C)-1; continue
            if C is None and snr is not None: C = 0.5*log(1+snr); continue
            if snr is None and D is not None: snr = 1/D - 1; continue
            if snr is not None and D is None: D = 1/(1+snr); continue
            if P is None and D is not None: P = 1-D; continue
            if P is not None and D is None: D = 1-P; continue
            if sigma is None and P is not None and snr is not None: sigma = sqrt(P/snr); continue
            if P is None and sigma is not None and snr is not None: P = sigma**2*snr; continue
            if snr is None and P is not None and sigma is not None: snr = P/sigma**2; continue
            break

        self.C = C 
        self.snr = snr
        self.sigma = sigma
        self.P = P
        self.D = D
    
    def ideal_pa(self, L):
        Pl = np.exp(-2*self.C*np.arange(0, L, 1)/L)
        return Pl/Pl.sum()

    def modified_pa(self, L, a, f):
        Pl = np.exp(-2*a*self.C*np.arange(0, L, 1)/L)
        flatstart = int(f*L)
        Pl[flatstart:] = np.exp(-2*a*self.C*f)
        return Pl/Pl.sum()

    def iterative_pa(self, L, gamma):
        Pl = np.zeros(L)
        Premain = self.P
        for l in range(L):
            Pblock = 2*gamma*(self.D + Premain)/L
            Pspread = Premain / (L-l+1)
            if Pblock > Pspread:
                Pl[l] = Pblock
                Premain -= Pblock
            else:
                Pl[l:] = Pspread
                break
        return Pl/Pl.sum()

    def generate(self, code, beta):
        return np.sqrt(self.P) * code.A @ beta + self.sigma * np.random.randn(code.n)

    fxls = {}
    @staticmethod
    def get_fxl(M):
        if M in Channel.fxls:
            return Channel.fxls[M]
        ss = np.arange(0, 8, 0.05)
        vals = np.zeros_like(ss)
        for i, s in enumerate(ss):
            U = np.random.randn(M, 1000)
            U[0,:] += s
            vals[i] = sc.special.softmax(U*s, axis=0)[0,:].mean()
        vals0 = vals.copy()
        vals[1:-1] = (vals[2:] + 2*vals[1:-1] + vals[:-2])/4
        vals[1:-1] = (vals[2:] + 2*vals[1:-1] + vals[:-2])/4
        Channel.fxls[M] = sc.interpolate.interp1d(
            np.concat(([-100000, -1000], -(ss[1:]), ss, [1000, 100000])), 
            np.concat(([1, 1], vals[1:], vals, [1, 1])),
            kind='cubic'
        )
        print(f'Computed fxl M = {M}', file=sys.stderr)
        return Channel.fxls[M]

    def amp_vecdenoiser(self, code, s, tausq):
        exponents = s.reshape((code.L, code.M)) * code.cl[:, np.newaxis] * np.sqrt(self.P) / tausq
        softmaxed = sc.special.softmax(exponents, axis=1) * code.cl[:, np.newaxis]
        return softmaxed.reshape((code.N,))*np.sqrt(self.P)

    def amp_se_term(self, code, tausq):
        return np.sum(self.get_fxl(code.M)(code.cl*np.sqrt(self.P/tausq))*code.Pl) 

    def begin_amp(self, code, y):
        beta = np.zeros(code.N)
        theta = y
        tausq = self.sigma**2 + self.P
        pterm = np.zeros(code.n)
        return beta, theta, tausq, pterm

    def amp(self, code, y, iters=15):
        beta, theta, tausq, pterm = self.begin_amp(code, y)
        beta, _, _, _ = self.specialized_amp(code, y, beta, theta, tausq, pterm, iters=iters)
        return beta

    def specialized_amp(self, code, y, beta, theta, tausq, pterm, iters=15):
        cterm = None
        beta = beta*np.sqrt(self.P)
        for t in range(iters):
            s = (code.lamda**beta - 1) + beta + code.A.T @ theta
            nbeta = self.amp_vecdenoiser(code, s, tausq)
            cterm = theta/tausq * (self.P - np.sum(nbeta**2)/code.n)
            ntheta = y - code.A @ nbeta + cterm - pterm
            # Methods of calculating state evolutiion:
            #     estimation - ntausq = np.sum(theta**2)/self.n
            #     true s.e.  - ntausq = sigma**2 + self.P*(1-self.amp_se_term(tausq)) 
            ntausq = self.sigma**2 + self.P*(1 - self.amp_se_term(code, tausq))
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta/np.sqrt(self.P), theta, tausq, cterm

    # def specialized_amp_dbg(self, y, snr, beta, theta, tausq, pterm, iters=15):
    #     cterm = None
    #     p_tau = np.zeros(iters)
    #     p_theta = np.zeros(iters)
    #     for t in range(iters):
    #         s = beta + code.A.T @ theta
    #         nbeta = self.amp_vecdenoiser(code, s, tausq)
    #         cterm = theta/tausq * (self.P - np.sum(nbeta**2)/self.n)
    #         ntheta = y - code.A @ nbeta + cterm - pterm
    #         # Methods of calculating state evolutiion:
    #         #     estimation - ntausq = np.sum(theta**2)/self.n
    #         #     true s.e.  - ntausq = ntausq = sigma**2 + self.P*(1-self.amp_se_term(tausq)) 
    #         ntausq = self.sigma**2 + self.P*(1 - self.amp_se_term(code, tausq))
    #         p_tau[t] = tausq
    #         p_theta[t] = np.sum(theta**2)/self.n
    #         theta = ntheta; beta = nbeta; tausq = ntausq
    #     return beta, theta, tausq, cterm, p_tau, p_theta

class SparseRegressionCode:

    def __init__(self, N=None, M=None, L=None, R=None, n=None, alpha=None, A=None):     
        while True:
            # N = M*L
            if N is None and M is not None and L is not None: N = M*L; continue
            if N is not None and M is None and L is not None: M = N//L; continue
            if N is not None and M is not None and L is None: L = N//M; continue
            # shape(A) = (n, N)
            if A is not None and N is None: N = np.shape(A)[1]; continue
            if A is not None and n is None: n = np.shape(A)[0]; continue
            if A is None and N is not None and n is not None: 
                if n*N*4 > 3e9:
                    raise CodeException(f"ERROR: SparseRegressionCode of size M={M}, L={L}, N={N}, n={n} would take {n*N*4/1e9:.1f}GB, aborting")
                A = np.random.randn(n, N)/np.sqrt(n)
                continue
            # alpha = n/N
            if alpha is None and n is not None and N is not None: alpha = n/N; continue
            if alpha is not None and n is not None and N is None: N = int(n/alpha); alpha = n/N; continue
            if alpha is not None and n is None and N is not None: n = int(alpha*N); alpha = n/N; continue
            # R = L*log(M)/n
            if R is None and M is not None and L is not None and n is not None: R = L*log(M)/n; continue
            if R is not None and M is not None and L is not None and n is None: n = int(L*log(M)/R); continue
            if R is not None and M is not None and L is None and n is not None: L = int(R*n/log(M)); continue
            if R is not None and M is None and L is not None and n is not None: M = int(exp(R*n/L)); continue
            break     
        if N is None or M is None or L is None or R is None or n is None or alpha is None or A is None:
            raise CodeException("Not enough information regarding shape of sparse regression code")
        if np.shape(A) != (n, N) or N != M*L:
            raise CodeException("Conflicting information regarding shape of sparse regression code")
        self.N = N
        self.M = M
        self.L = L
        self.R = L*log(M)/n
        self.n = n
        self.alpha = n/N
        self.A = A
        self.lamda = 1

    def set_power_alloc(self, Pl):
        self.Pl = Pl
        self.cl = np.sqrt(self.n*self.Pl)

    def flat_power_alloc(self):
        self.set_power_alloc(np.ones(self.L)/self.L)

    def ideal_power_alloc(self, channel=None):
        if channel is None: channel = Channel(C=self.R)
        self.set_power_alloc(channel.ideal_pa(self.L))

    def modified_power_alloc(self, a, f, channel=None):
        if channel is None: channel = Channel(C=self.R)
        self.set_power_alloc(channel.modified_pa(self.L, a, f))

    def iterative_power_alloc(self, lamda, gamma, channel=None):
        if channel is None: channel = Channel(C=self.R)
        self.set_power_alloc(channel.iterative_pa(self.L, gamma))

    def greedy_power_alloc(self):
        cs_sq = 2*self.R/self.L * (1 - 2*self.R/self.L)**np.arange(0, self.L, 1)
        self.Pl = cs_sq
        self.cl = np.sqrt(self.n*self.Pl)
    
    def beta_from_betavals(self, betavals):
        b = np.zeros(self.N)
        b[np.arange(0, self.N, self.M) + betavals] = np.sqrt(self.n*self.Pl)
        return b

    def betavals_from_beta(self, beta):
        return np.argmax(beta.reshape((self.L, self.M)), axis=1)

    def beta_uncertainty(self, beta):
        return 1 - np.mean(np.max(beta.reshape((self.L, self.M)), axis=1)/np.sqrt(self.n*self.Pl))

    def generate_y(self):
        return np.random.randn(self.n)

    def generate_betavals(self):
        return np.array(np.random.rand(self.L)*self.M, dtype=np.int32)
    
    def betavals_error_rate(self, betavals1, betavals2):
        return 1 - np.sum(betavals1 == betavals2)/self.L

    def diffusion(self, y, iters=5, delta_i = 0.1, total_delta = 4, amp_iters=8):
        iters = int(total_delta/delta_i)
        t0 = exp(2*self.R)-1
        z = y*t0
        beta, theta, tausq, pterm = Channel(snr=t0).begin_amp(self, y)
        for i in range(iters):
            t = t0 + i * delta_i
            beta, theta, tausq, cterm = Channel(snr=t).specialized_amp(self, z/t, beta, theta, tausq, pterm/t, iters=amp_iters)
            pterm += delta_i*cterm
            z = z + delta_i*(self.A @ beta) + np.random.randn(self.n)*np.sqrt(delta_i)
        t = t0 + iters*delta_i
        beta, _, _, _ = Channel(snr=t).specialized_amp(self, z/t, beta, theta, tausq, pterm/t, iters=amp_iters)
        return beta

    def diffusion_dbg(self, y, iters=5, delta_i = 0.1, total_delta = 4, amp_iters=5):
        iters = int(total_delta/delta_i)
        t0 = exp(2*self.R)-1
        z = y*t0
        beta = np.zeros(self.N)
        theta = y
        sigma = np.sqrt(1/t0)
        tausq = sigma**2 + 1
        pterm = np.zeros(self.n)
        p1_errs = np.zeros(iters)
        p1_qerrs = np.zeros(iters)
        p1_z = np.zeros(iters)
        p1_u = np.zeros(iters)
        p2_tau = np.zeros(amp_iters*iters)
        p2_theta = np.zeros(amp_iters*iters)
        p2_sigma = np.zeros(amp_iters*iters)
        for i in range(iters):
            t = t0 + i * delta_i
            sigma = np.sqrt(1/t)
            beta, theta, tausq, cterm, p_tau, p_theta = self.specialized_amp_dbg(z/t, t, beta, theta, tausq, pterm/t, iters=amp_iters)
            p2_tau[i*amp_iters:(i+1)*amp_iters] = p_tau
            p2_theta[i*amp_iters:(i+1)*amp_iters] = p_theta
            p2_sigma[i*amp_iters:(i+1)*amp_iters] = sigma**2
            pterm += delta_i*cterm
            p1_qerrs[i] = np.mean((y - self.A @ self.beta_from_betavals(self.betavals_from_beta(beta)))**2)
            p1_errs[i] = np.mean((y - self.A @ beta)**2)
            p1_z[i] = np.mean((y - z/t)**2)
            p1_u[i] = self.beta_uncertainty(beta)
            z = z + delta_i*(self.A @ beta) + np.random.randn(self.n)*np.sqrt(delta_i)
        t = t0 + iters*delta_i
        beta, theta, tausq, cterm = self.specialized_amp(z/t, t, beta, theta, tausq, pterm/t, iters=amp_iters)
        
        plt.title(f'delta_i = {delta_i:.4f}, total_delta={total_delta:.4f}, R={self.R:.4f}')
        plt.plot(range(iters), p1_errs, label='y - Abeta')
        plt.plot(range(iters), p1_qerrs, label='y - Abetahat')
        plt.plot(range(iters), p1_z, label='y - z/t')
        plt.plot(range(iters), p1_u, label='beta uncertainty')
        plt.grid(); plt.legend(); plt.show()

        plt.title(f'delta_i = {delta_i:.4f}, total_delta={total_delta:.4f}. R={self.R:.4f}')
        plt.plot(range(amp_iters*iters), p2_tau, label='tau^2')
        plt.plot(range(amp_iters*iters), p2_theta, label='||theta||^2/n')
        plt.plot(range(amp_iters*iters), p2_sigma, label='sigma^2')
        plt.grid(); plt.legend(); plt.show()
        
        return beta

    def greedy_encode(self, y):
        r = y
        betavals = np.zeros(self.L, dtype=np.int32)
        for l in range(self.L):
            am = np.argmax(self.A[:,(l*self.M):((l+1)*self.M)].T @ r)
            betavals[l] = am
            r = r - np.sqrt(self.n * self.Pl[l]) * self.A[:, l*self.M + am]
        return betavals

    def encode_u(self, y, **kwargs):
        beta = self.diffusion(y, **kwargs)
        betavals = self.betavals_from_beta(beta)
        betahat = self.beta_from_betavals(betavals)
        return self.betavals_from_beta(beta), self.beta_uncertainty(beta), np.sum((beta-betahat)**2)/self.n

    def encode(self, y, **kwargs):
        beta = self.diffusion(y, **kwargs)
        return self.betavals_from_beta(beta)

    def decode(self, betavals):
        return self.A @ self.beta_from_betavals(betavals)

    def print_csv_header():
        print('M,L,n',end='')

    def print_csv_row(self):
        print(f'{self.M},{self.L},{self.n}',end='')

    def eprint(self):
        print(f'SparseRegressionCode: M = {self.M}, L = {self.L}, n = {self.n}, R = {self.R}', file=sys.stderr)
