import numpy as np
import scipy as sc
from math import log, sqrt, exp
import sys

from typing import TypeAlias, Optional

beta_t: TypeAlias = np.ndarray     # array of floats of length ML 
betavals_t: TypeAlias = np.ndarray # array of ints between 0 and M of length L
Pl_t: TypeAlias = np.ndarray       # array of positive floats of length L
y_t: TypeAlias = np.ndarray        # array of floats of length n

# def generate_betavals(code: SparseRegressionCode) -> betavals_t:
#     return np.array(np.random.rand(code.L)*code.M, dtype=np.int32)

class CodeException(Exception):

    def __init__(self, *args, **kwargs):
        Exception.__init__(self, *args, **kwargs)

    def __str__(self):
        return Exception.__str__(self)


class Channel:

    C: float
    snr: float
    sigma: float
    P: float
    D: float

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


class SparseRegressionCode:

    N: int
    M: int
    L: int
    R: float
    n: int
    alpha: float
    A: np.ndarray

    def __str__(self):
        return f'M={self.M}, L={self.L}, n={self.n}, R={self.R:.3f}'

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
                    raise CodeException(f"SparseRegressionCode of size M={M}, L={L}, N={N}, n={n} would take {n*N*4/1e9:.1f}GB, aborting")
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
            raise CodeException("Not enough information in SparseRegressionCode")
        if np.shape(A) != (n, N) or N != M*L:
            raise CodeException("Conflicting information in SparseRegressionCode")
        self.N = N
        self.M = M
        self.L = L
        self.R = L*log(M)/n
        self.n = n
        self.alpha = n/N
        self.A = A

    def generate_source_y(self) -> y_t:
        return np.random.randn(self.n)

class PowerAlloc:

    FLAT = 0
    GREEDY = 1
    IDEAL = 2
    MODIFIED = 3
    ITERATIVE = 5
    CUSTOM = 6
    COUNT = 7

    strategy: int
    code: SparseRegressionCode
    Pl: Pl_t
    cl: Pl_t

    def __str__(self):
        if self.strategy == self.FLAT:
            return 'flat'
        elif self.strategy == self.GREEDY:
            return 'greedy'
        elif self.strategy == self.IDEAL:
            return 'ideal'
        elif self.strategy == self.MODIFIED:
            return f'(mod a={self.a} f={self.f})'
        elif self.strategy == self.ITERATIVE:
            return f'(iter gamma={self.gamma})'
        elif self.strategy == self.CUSTOM:
            return 'custom'
        else:
            return '???'

    def __init__(self, code: SparseRegressionCode, strategy: int, Pl=None, chan=None, a=None, f=None, gamma=None):
        self.strategy = strategy
        self.code = code
        if strategy == self.FLAT:
            self.Pl = np.ones(code.L)/code.L
        elif strategy == self.IDEAL:
            Pl = np.exp(-2*chan.C*np.arange(0, code.L, 1)/code.L)
            self.Pl = Pl/np.sum(Pl)
        elif strategy == self.MODIFIED:
            if chan is None or a is None or f is None:
                raise CodeException("Insufficient information in PowerAlloc")
            Pl = np.exp(-2*a*chan.C*np.arange(0, code.L, 1)/code.L)
            flatstart = int(f*code.L)
            Pl[flatstart:] = np.exp(-2*a*chan.C*f)
            self.a = a; self.f = f
            self.Pl = Pl/np.sum(Pl)
        elif strategy == self.ITERATIVE:
            if chan is None or gamma is None:
                raise CodeException("Insufficient information in PowerAlloc")
            Pl = np.zeros(code.L)
            Premain = 1
            for l in range(code.L):
                Pblock = 2*gamma*(chan.D + Premain)/code.L
                Pspread = Premain / (code.L-l+1)
                if Pblock > Pspread:
                    Pl[l] = Pblock
                    Premain -= Pblock
                else:
                    Pl[l:] = Pspread
                    break
            self.gamma = gamma
            self.Pl = Pl/np.sum(Pl)
        elif strategy == self.CUSTOM:
            if Pl is None:
                raise CodeException("Insufficient information in PowerAlloc")
            self.Pl = Pl/np.sum(Pl)
        elif strategy == self.GREEDY:
            self.Pl = 2*code.R/code.L * (1 - 2*code.R/code.L)**np.arange(0, code.L, 1)
        else:
            raise CodeException("Wrong strategy in PowerAlloc")
        
        self.cl = np.sqrt(self.code.n*self.Pl)

    def dequantize(self, betavals):
        b = np.zeros(self.code.N)
        b[np.arange(0, self.code.N, self.code.M) + betavals] = self.cl
        return b
    
    def quantize(self, beta):
        return np.argmax(beta.reshape((self.code.L, self.code.M)), axis=1)

    def quant_uncertainty(self, beta):
        return 1 - np.mean(np.max(beta.reshape((self.code.L, self.code.M)), axis=1)/self.cl)

    def quant_power_uncertainty(self, beta):
        beta2 = self.dequantize(self.quantize(beta))
        return np.sum((beta-beta2)**2)/self.code.n
    
    def betavals_error_rate(self, betavals1, betavals2):
        return 1 - np.sum(betavals1 == betavals2)/self.code.L

class Encoder:

    code: SparseRegressionCode
    pa: PowerAlloc
    chan: Optional[Channel]

    def __init__(self, code: SparseRegressionCode, pa: PowerAlloc, chan: Optional[Channel]):
        self.code = code
        self.pa = pa
        self.chan = chan
    
    def run(self, y: y_t) -> beta_t:
        """Computes E[beta | y]"""
        return self.pa.dequantize(self.encode(y))

    def encode(self, y: y_t) -> betavals_t:
        """Computes betavals | y"""
        return self.pa.quantize(self.run(y))
    
    def encodeu(self, y: y_t) -> tuple[betavals_t, float, float]:
        """Computes betavals | y and gives the uncertainty and power uncertainty"""
        beta = self.run(y)
        betavals = self.pa.quantize(beta)
        betahat = self.pa.dequantize(betavals)
        D = np.mean((y - self.code.A @ betahat)**2)
        return betavals, D, self.pa.quant_uncertainty(beta), self.pa.quant_power_uncertainty(beta)


class GreedyEncoder(Encoder):

    def __init__(self, code: SparseRegressionCode, pa: PowerAlloc):
        if pa is None: pa = PowerAlloc(code, PowerAlloc.GREEDY)
        Encoder.__init__(self, code, pa, None)

    def encode(self, y: y_t) -> betavals_t:
        r = y
        betavals = np.zeros(self.code.L, dtype=np.int32)
        for l in range(self.code.L):
            am = np.argmax(self.code.A[:,(l*self.code.M):((l+1)*self.code.M)].T @ r)
            betavals[l] = am
            r = r - self.pa.cl[l] * self.code.A[:, l*self.code.M + am]
        return betavals

class AMPEncoder(Encoder):
    
    code: SparseRegressionCode
    pa: PowerAlloc
    chan: Optional[Channel]

    def __init__(self, code: SparseRegressionCode, pa: PowerAlloc, chan: Channel, iters = 15, lamda = 1):
        Encoder.__init__(self, code, pa, chan)
        self.fxl = self.get_fxl(self.code.M)
        self.lamda = lamda
        self.iters = iters

    fxls = {}
    @staticmethod
    def get_fxl(M):
        if M in AMPEncoder.fxls:
            return AMPEncoder.fxls[M]
        ss = np.arange(0, 8, 0.05)
        vals = np.zeros_like(ss)
        for i, s in enumerate(ss):
            U = np.random.randn(M, 1000)
            U[0,:] += s
            vals[i] = sc.special.softmax(U*s, axis=0)[0,:].mean()
        vals[1:-1] = (vals[2:] + 2*vals[1:-1] + vals[:-2])/4
        vals[1:-1] = (vals[2:] + 2*vals[1:-1] + vals[:-2])/4
        AMPEncoder.fxls[M] = sc.interpolate.interp1d(
            np.concat(([-100000, -1000], -(ss[1:]), ss, [1000, 100000])), 
            np.concat(([1, 1], vals[1:], vals, [1, 1])),
            kind='cubic'
        )
        print(f'Computed fxl M = {M}', file=sys.stderr)
        return AMPEncoder.fxls[M]

    def denoiser(self, s: beta_t, tausq: float) -> beta_t:
        """Computes E[beta | beta + N(0, tausq) = s]"""
        exponents = s.reshape((self.code.L, self.code.M)) * self.pa.cl[:, np.newaxis] / tausq
        softmaxed = sc.special.softmax(exponents, axis=1) * self.pa.cl[:, np.newaxis]
        return softmaxed.reshape((self.code.N,))

    def se_term(self, tausq: float) -> float:
        """Computes x_t from SPARC AMP paper"""
        return np.sum(self.fxl(self.pa.cl*np.sqrt(1/tausq))*self.pa.Pl) 

    def run_special_init(self, y: y_t) -> tuple[y_t, beta_t, y_t, float, y_t]:
        beta = np.zeros(self.code.N)
        y = y/np.sqrt(1-self.chan.D)
        theta = np.copy(y)
        tausq = 1/(1-self.chan.D)
        pterm = np.zeros(self.code.n)
        return y, beta, theta, tausq, pterm

    def run_specialab(self, y: y_t, beta: beta_t, theta: y_t, tausq: float, pterm: y_t) -> tuple[beta_t, y_t, float, y_t]:
        cterm = None
        for t in range(self.iters):
            s = (self.lamda**beta - 1) + beta + self.code.A.T @ theta
            nbeta = self.denoiser(s, tausq)
            cterm = theta/tausq * (1 - np.sum(nbeta**2)/self.code.n)
            ntheta = y - self.code.A @ nbeta + cterm - pterm
            ntausq = self.chan.D/(1-self.chan.D) + (1 - self.se_term(tausq))
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta, theta, tausq, cterm

    def run_specialb(self, y: y_t, dk: float, z: beta_t, beta: beta_t, theta: y_t, tausq: float, pterm: y_t) -> tuple[beta_t, y_t, float, y_t]:
        cterm = None
        for t in range(self.iters):
            s = (self.lamda**beta - 1) + beta + self.code.A.T @ theta
            # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
            nbeta = self.denoiser((s + z*tausq)/(1 + tausq*dk), tausq)
            cterm = theta/tausq * (1 - np.sum(self.denoiser(s, tausq)**2)/self.code.n)
            ntheta = y - self.code.A @ nbeta + cterm/(1 + tausq*dk) - pterm*tausq/(1+tausq*dk)
            ntausq = self.chan.D/(1-self.chan.D) + (1 - self.se_term(tausq/(1+tausq*dk)))
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta, theta, tausq, cterm

    def run(self, y: y_t) -> beta_t:
        beta = np.zeros(self.code.N)
        y = y/np.sqrt(1-self.chan.D)
        theta = y
        tausq = 1/(1-self.chan.D)
        for t in range(self.iters):
            s = (self.lamda**beta - 1) + beta + self.code.A.T @ theta
            nbeta = self.denoiser(s, tausq)
            ntheta = y - self.code.A @ nbeta + theta/tausq * (1 - np.sum(nbeta**2)/self.code.n)
            ntausq = self.chan.D/(1-self.chan.D) +  (1 - self.se_term(tausq))
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta

class DiffusionEncoder(Encoder):

    def __init__(self, code: SparseRegressionCode, pa: PowerAlloc, totalt = 1.0, deltat = 0.1, amp_iters = 15, amp_lamda = 1):
        Encoder.__init__(self, code, pa, None)
        self.totalt = 1.0
        self.deltat = 0.1
        self.amp = AMPEncoder(code, pa, Channel(C=code.R), iters=amp_iters, lamda=amp_lamda)

    def run(self, y: y_t) -> beta_t:
        y, beta, theta, tausq, pterm = self.amp.run_special_init(y)
        z = np.zeros_like(beta)
        num_iters = int(self.totalt/self.deltat)
        for k in range(num_iters):
            dk = k * self.deltat
            beta, theta, tausq, cterm  = self.amp.run_specialb(y, dk, z, beta, theta, tausq, pterm)
            pterm += self.deltat * cterm
            z = z + self.deltat * beta + np.sqrt(self.deltat) * np.random.randn(self.code.N)
        beta, _, _, _ = self.amp.run_specialb(y, num_iters*self.deltat, z, beta, theta, tausq, pterm)
        return beta


class ABDiffusionEncoder(Encoder):

    def __init__(self, code: SparseRegressionCode, pa: PowerAlloc, totalt = 1.0, deltat = 0.1, amp_iters = 15, amp_lamda = 1):
        Encoder.__init__(self, code, pa, None)
        self.totalt = 1.0
        self.deltat = 0.1
        self.amp = AMPEncoder(code, pa, Channel(C=code.R), iters=amp_iters, lamda=amp_lamda)

    def run(self, y: y_t) -> beta_t:
        y, beta, theta, tausq, pterm = self.amp.run_special_init(y)
        t0 = self.amp.chan.snr
        z = y*t0
        num_iters = int(self.totalt/self.deltat)
        for k in range(num_iters):
            t = t0 + k * self.deltat
            self.amp.chan = Channel(snr=t)
            beta, theta, tausq, cterm = self.amp.run_specialab(z/t, beta, theta, tausq, pterm)
            pterm += self.deltat * cterm
            z = z + self.deltat * (self.code.A @ beta) + np.sqrt(self.deltat) * np.random.randn(self.code.n)
        t = t0 + num_iters*self.deltat
        self.amp.chan = Channel(snr=t)
        beta, _, _, _ = self.amp.run_specialab(z/t, beta, theta, tausq, pterm)
        return beta


    
