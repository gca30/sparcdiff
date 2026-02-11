import numpy as np
import scipy as sc
from math import log, sqrt, exp
import sys
import matplotlib.pyplot as plt

class SparseRegressionCode:

    @staticmethod
    def from_object(o):
        code = SparseRegressionCode(M=o['M'], L=o['L'], n=o['n'])
        if o['pa'] == 'flat':
            code.flat_power_alloc()
        elif o['pa'] == 'ideal':
            code.ideal_power_alloc()
        elif o['pa'] == 'greedy':
            code.greedy_power_alloc()
        elif o['pa']['_'] == 'mod':
            code.modified_power_alloc(o['pa']['a'], o['pa']['f'])
        elif o['pa']['_'] == 'iter':
            code.iterative_power_alloc(o['pa']['gamma'])
        return code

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
                    raise Exception(f"SparseRegressionCode of size M={M}, L={L}, N={N}, n={n} would take {n*N*4/1e9:.1f}GB, aborting")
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
            raise Exception("Not enough information in SparseRegressionCode")
        if np.shape(A) != (n, N) or N != M*L:
            raise Exception("Conflicting information in SparseRegressionCode")
        self.pas = 'flat'
        self.Pl = np.ones(L)/L
        self.cl = np.sqrt(n*self.Pl)
        self.N = N
        self.M = M
        self.L = L
        self.R = L*log(M)/n
        self.n = n
        self.alpha = n/N
        self.A = A

    def flat_power_alloc(self):
        """Sets the power allocation to be flat"""
        L, n = self.L, self.n
        self.pas = 'flat'
        self.Pl = np.ones(L)/L
        self.cl = np.sqrt(n*self.Pl)

    def greedy_power_alloc(self):
        """Sets the power allocation to use greedy strategy"""
        L, n, R = self.L, self.n, self.R
        self.pas = 'greedy'
        self.Pl = 2*R/L * (1 - 2*R/L)**np.arange(0, L, 1)
        self.cl = np.sqrt(n*self.Pl)

    def ideal_power_alloc(self, C = None):
        """Sets the power allocation to use ideal strategy"""
        if C is None: C = self.R
        L, n = self.L, self.n
        Pl = np.exp(-2*C*np.arange(0, L, 1)/L)
        self.pas = 'ideal'
        self.Pl = Pl/np.sum(Pl)
        self.cl = np.sqrt(n*self.Pl)

    def modified_power_alloc(self, a, f, C = None):
        """Sets the power allocation to use modified strategy (ideal + slower decay + flattened end)"""
        if C is None: C = self.R
        L, n = self.L, self.n
        Pl = np.exp(-2*a*C*np.arange(0, L, 1)/L)
        flatstart = int(f*L)
        Pl[flatstart:] = np.exp(-2*a*C*f)
        self.pas = 'mod'
        self.a = a; self.f = f
        self.Pl = Pl/np.sum(Pl)
        self.cl = np.sqrt(n*self.Pl)

    def iterative_power_alloc(self, gamma, C = None):
        """Sets the power allocation to the iterative strategy (defined in the decimation paper)"""
        if C is None: C = self.R
        L, n = self.L, self.n
        Pl = np.zeros(L)
        Premain = 1
        D = np.exp(-2*C)
        for l in range(L):
            Pblock = 2*gamma*(D + Premain)/L
            Pspread = Premain / (L-l+1)
            if Pblock > Pspread:
                Pl[l] = Pblock
                Premain -= Pblock
            else:
                Pl[l:] = Pspread
                break
        self.pas = 'iter'
        self.gamma = gamma
        self.Pl = Pl/np.sum(Pl)
        self.cl = np.sqrt(n*self.Pl)

    def rand_y(self) -> y_t:
        return np.random.randn(self.n)

    def rand_qbeta(self) -> qbeta_t:
        return np.array(np.random.rand(self.L)*self.M, dtype=np.int32)

    def dequantize(self, qbeta: qbeta_t, factor=1):
        b = np.zeros(self.N)
        b[np.arange(0, self.N, self.M) + qbeta] = self.cl*factor
        return b
    
    def quantize(self, beta) -> qbeta_t:
        return np.argmax(beta.reshape((self.L, self.M)), axis=1)

    def quant_uncertainty(self, beta, factor=1):
        return 1 - np.mean(np.max(beta.reshape((self.L, self.M)), axis=1)/(self.cl*factor))

    def quant_power_uncertainty(self, beta, factor=1):
        beta2 = self.dequantize(self.quantize(beta), factor)
        return np.sum((beta-beta2)**2)/self.n
    
    def qbeta_error_rate(self, a: qbeta_t, b: qbeta_t):
        return 1 - np.sum(a == b)/self.L

    def denoise_beta(self, s, tausq, factor=1):
        L, M, cl = self.L, self.M, self.cl*factor
        exponents = s.reshape((L, M)) * cl[:, np.newaxis] / tausq
        softmaxed = sc.special.softmax(exponents, axis=1) * cl[:, np.newaxis]
        return softmaxed.reshape((L*M,))
    

class Encoder:

    def __init__(self, code, factor=1):
        self.code = code
        self.factor = factor
    
    def run(self, y):
        """Computes E[beta | y] (gives uncertain estimate)"""
        return self.code.dequantize(self.encode(y), self.factor)

    def encode(self, y) -> qbeta_t:
        """Computes qbeta | y (gives already qunatized estimate)"""
        return self.code.quantize(self.run(y))
    
    def encodeu(self, y) -> tuple[qbeta_t, float, float, float]:
        """Computes qbeta | y and gives the quantized value, quantization error, uncertainty and power uncertainty"""
        beta = self.run(y)
        qbeta = self.code.quantize(beta)
        betahat = self.code.dequantize(qbeta, self.factor)
        D = np.mean((y - self.code.A @ betahat)**2)
        return qbeta, D, self.code.quant_uncertainty(beta, self.factor), self.code.quant_power_uncertainty(beta, self.factor)


class GreedyEncoder(Encoder):

    def __init__(self, code):
        Encoder.__init__(self, code)

    def encode(self, y) -> qbeta_t:
        L, M, A, cl = self.code.L, self.code.M, self.code.A, self.code.cl
        r = y
        qbeta = np.zeros(L, dtype=np.int32)
        for l in range(L):
            am = np.argmax(A[:,(l*M):((l+1)*M)].T @ r)
            qbeta[l] = am
            r = r - cl[l] * A[:, l*M + am]
        return qbeta

class AMPEncoder(Encoder):

    def __init__(self, code, factor = 1, totalp=1, iters = 15, lamda = 1):
        Encoder.__init__(self, code, factor=factor)
        self.fxl = self.get_fxl(self.code.M)
        self.lamda = lamda
        self.factor = factor
        self.totalp = totalp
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

    @staticmethod
    def se_term(code, tausq, factor=1):
        """Computes x_t from SPARC AMP paper"""
        L, M, cl, Pl = code.L, code.M, code.cl*factor, code.Pl
        return np.sum(get_fxl(M)(cl*np.sqrt(1/tausq))*Pl)

    def run1_init(self, y) -> tuple[beta_t, y_t, float, y_t]:
        N, n = self.code.N, self.code.n
        beta = np.zeros(N)
        theta = np.copy(y)
        tausq = 1
        pterm = np.zeros(n)
        return beta, theta, tausq, pterm

    def run1_ab(self, y, beta, theta, tausq, pterm) -> tuple[beta_t, y_t, float, y_t]:
        N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        cterm = None
        P = self.factor**2
        sigmasq = self.totalp - P
        for t in range(self.iters):
            s = (self.lamda**beta - 1) + beta + A.T @ theta
            nbeta = self.denoiser(s, tausq)
            cterm = theta/tausq * (P - np.sum(nbeta**2)/n)
            ntheta = y - A @ nbeta + cterm - pterm
            ntausq = sigmasq + P*(1 - self.se_term(tausq))
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta, theta, tausq, cterm

    def debug_run1_ab(self, y, beta, theta, tausq, pterm):
        N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        cterm = None
        P = self.factor**2
        sigmasq = self.totalp - P
        dbg_theta = np.zeros(self.iters)
        dbg_tausq = np.zeros(self.iters)
        for t in range(self.iters):
            s = (self.lamda**beta - 1) + beta + A.T @ theta
            nbeta = self.denoiser(s, tausq)
            cterm = theta/tausq * (P - np.sum(nbeta**2)/n)
            ntheta = y - A @ nbeta + cterm - pterm
            ntausq = sigmasq + P*(1 - self.se_term(tausq))
            dbg_theta[t] = np.mean(theta**2)
            dbg_tausq[t] = tausq
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta, theta, tausq, cterm, dbg_theta, dbg_tausq

    def run1_b(self, y, dk, z, beta, theta, tausq, pterm) -> tuple[beta_t, y_t, float, y_t]:
        # N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        # cterm = None
        # P = self.factor**2
        # sigmasq = self.totalp - P
        # for t in range(self.iters):
        #     s = (lamda**beta - 1) + beta + A.T @ theta
        #     # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
        #     nbeta = self.denoiser((s + z*tausq)/(1 + ntausq*dk), tausq)
        #     cterm = theta/tausq * (P - np.sum(self.denoiser(s, tausq)**2)/n)
        #     ntheta = y - A @ nbeta + cterm - pterm
        #     ntausq = sigmasq + P*(1 - self.se_term(tausq/(1+tausq*dk)))
        #     # combined var: 1/(1/tausq+dk) = tausq/(1+dk*tausq)
        #     theta = ntheta; beta = nbeta; tausq = ntausq
        # return beta, theta, tausq, cterm
        N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        cterm = None
        P = self.factor**2
        sigmasq = self.totalp - P
        for t in range(self.iters):
            s = (lamda**beta - 1) + beta + A.T @ theta
            # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
            nbeta = self.denoiser(s + z*tausq, tausq)
            cterm = theta/tausq * (P - np.sum(self.denoiser(s, tausq)**2)/n)
            ntheta = y - A @ nbeta + cterm/(1 + tausq*dk) - pterm
            cterm = cterm/self.code.alpha*dk * (P - np.sum(nbeta**2)/n)
            ntausq = sigmasq + P*(1 - self.se_term(tausq/(1+tausq*dk)))
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta, theta, tausq, cterm

    def debug_run1_b(self, y, dk, z, beta, theta, tausq, pterm):
        N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        cterm = None
        P = self.factor**2
        sigmasq = self.totalp - P
        dbg_theta = np.zeros(self.iters)
        dbg_tausq = np.zeros(self.iters)
        for t in range(self.iters):
            s = (lamda**beta - 1) + beta + A.T @ theta
            # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
            nbeta = self.denoiser(s + z*tausq, tausq)
            cterm = theta/tausq * (P - np.sum(self.denoiser(s, tausq)**2)/n)
            ntheta = y - A @ nbeta + cterm/(1 + tausq*dk) - pterm
            cterm = cterm/self.code.alpha*dk * (P - np.sum(nbeta**2)/n)
            ntausq = sigmasq + P*(1 - self.se_term(tausq/(1+tausq*dk)))
            dbg_theta[t] = np.mean(theta**2)
            dbg_tausq[t] = tausq
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta, theta, tausq, cterm, dbg_theta, dbg_tausq

    def run1_m(self, ngamma, beta, theta, tausq, pterm, sterm, rhokappa, rho0, omegaterm):
        N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        P = self.factor**2
        sigmasq = self.totalp - P
        cterm = None
        omegasq = None
        # sterm is sum_k delta_k/rhokappa beta^kT
        # pterm is sum_k delta_k/rhokappa theta^kT-1/n E[div eta...] 
        # omegaterm is \sum delta_k^2/rhokappa^2 omegasq_kT
        for t in range(self.iters):
            s = (lamda**beta - 1) + beta + A.T @ theta - sterm
            # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
            nbeta = self.denoiser(s*rhokappa/rho0, tausq*(rhokappa/rho0)**2)
            cterm = (rho0/rhokappa)**2 * theta/tausq * (P - np.sum(nbeta**2)/n)
            ntheta = ngamma - A @ nbeta + cterm - pterm
            omegasq = P*(1 - self.se_term(tausq*(rhokappa/rho0)**2))
            ntausq = omegasq + (rho0**2*sigmasq + rhokappa-rho0)/rhokappa**2 + omegaterm
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta, theta, tausq, cterm, omegasq

    def run(self, y):
        N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        beta = np.zeros(N)
        theta = y
        tausq = 1
        P = self.factor**2
        sigmasq = self.totalp - P
        for t in range(self.iters):
            s = (lamda**beta - 1) + beta + A.T @ theta
            nbeta = self.code.denoise_beta(s, tausq)
            ntheta = y - A @ nbeta + theta/tausq * (P - np.sum(nbeta**2)/n)
            ntausq = sigmasq +  P*(1 - self.se_term(tausq))
            theta = ntheta; beta = nbeta; tausq = ntausq
        return beta

class DiffusionEncoder(Encoder):

    def __init__(self, code, totalt = 1.0, deltat = 0.1, amp_iters = 15, amp_lamda = 1, debug=False):
        Encoder.__init__(self, code, factor=np.sqrt(1-np.exp(-2*code.R)))
        self.totalt = totalt
        self.deltat = deltat
        self.debug = debug
        self.amp_iters = amp_iters
        self.amp_lamda = amp_lamda

class Diffusion0Encoder(Diffusion1Encoder):

    def run(self, y):
        N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
        t0 = np.exp(2*code.R)-1
        gamma = y*t0
        final_beta = None
        for dif_i, dif_t in enumerate(dif_ts):
            P = t0/(1+t0)
            sigmasq = 1/(1+t0)
            theta = gamma/dif_t
            tausq = 1
            beta = np.zeros(N)
            for amp_t in range(self.amp_iters):
                s = (lamda**beta - 1) + beta + A.T @ theta
                nbeta = self.code.denoise_beta(s, tausq)
                ntheta = gamma/dif_t - A @ nbeta + theta/tausq * (P - np.sum(nbeta**2)/n)
                ntausq = sigmasq +  P*(1 - AMPEncoder.se_term(self.code, tausq))
                theta = ntheta; beta = nbeta; tausq = ntausq
            final_beta = beta
            gamma = gamma + (A@beta)*self.deltat + np.random.randn(n)*np.sqrt(self.deltat)
        return final_beta

class MDiffusionEncoder(Encoder):

    def __init__(self, code, totalt = 1.0, deltat = 0.1, amp_iters = 15, amp_lamda = 1, debug=False):
        # factor = sqrt(1-D) = sqrt(1-e^(-2R))
        Encoder.__init__(self, code, factor=np.sqrt(1-np.exp(-2*code.R)))
        self.totalt = totalt
        self.deltat = deltat
        self.debug = debug
        self.amp = AMPEncoder(code, factor=self.factor, iters=amp_iters, lamda=amp_lamda)

    # run1_m(self, ngamma, beta, theta, tausq, pterm, sterm, rhokappa, rho0, omegaterm):
    #     return beta, theta, tausq, cterm, omegasq

    def run(self, y):
        deltat, ai, A = self.deltat, self.amp.iters, self.code.A
        beta, theta, tausq, pterm = self.amp.run1_init(y)
        num_iters = int(self.totalt/deltat)
        # sterm is sum_k delta_k/rhokappa beta^kT
        # pterm is sum_k delta_k/rhokappa theta^kT-1/n E[div eta...] 
        # omegaterm is sum_k delta_k^2/rhokappa^2 omegasq_kT
        sterm = np.zeros(self.code.N)
        omegaterm = 0
        z = y
        rho0 = 1
        for k in range(num_iters):
            rhokappa = rho0 + k*deltat
            beta, theta, tausq, cterm, omegasq = self.amp.run1_m(z/rhokappa, beta, theta, tausq, pterm/rhokappa, sterm/rhokappa, rhokappa, rho0, omegaterm/rhokappa**2)
            sterm += deltat * beta
            pterm += cterm*deltat
            omegaterm += deltat**2 * omegasq
            z = z + deltat * (A@beta) + np.sqrt(deltat) * np.random.randn(self.code.n)
        # beta, _, _, _, _, _ = self.amp.run1_m(y, num_iters*deltat, z, beta, theta, tausq, pterm)
        return beta
    

class BDiffusionEncoder(Encoder):

    def __init__(self, code, totalt = 1.0, deltat = 0.1, amp_iters = 15, amp_lamda = 1, debug=False):
        # factor = sqrt(1-D) = sqrt(1-e^(-2R))
        Encoder.__init__(self, code, factor=np.sqrt(1-np.exp(-2*code.R)))
        self.totalt = totalt
        self.deltat = deltat
        self.debug = debug
        self.amp = AMPEncoder(code, factor=self.factor, iters=amp_iters, lamda=amp_lamda)

    def run(self, y):
        deltat, ai = self.deltat, self.amp.iters
        beta, theta, tausq, pterm = self.amp.run1_init(y)
        z = np.zeros_like(beta)
        num_iters = int(self.totalt/deltat)
        p_theta = np.zeros(num_iters*ai)
        p_tausq = np.zeros(num_iters*ai)
        for k in range(num_iters):
            dk = k * deltat
            beta, theta, tausq, pterm, dbg_theta, dbg_tausq  = self.amp.debug_run1_b(y, dk, z, beta, theta, tausq, pterm)
            p_theta[(k*ai):((k+1)*ai)] = dbg_theta
            p_tausq[(k*ai):((k+1)*ai)] = dbg_tausq
            z = z + deltat * beta + np.sqrt(deltat) * np.random.randn(self.code.N)
        beta, _, _, _ = self.amp.run1_b(y, num_iters*deltat, z, beta, theta, tausq, pterm)
        if self.debug != False:
            plt.plot(range(num_iters*ai), p_theta, label='$||\\theta^t||^2/n$')
            plt.plot(range(num_iters*ai), p_tausq, label='$\\tau_t^2$')
            plt.legend()
            plt.grid()
            plt.title('B Diffusion iterations')
            plt.show()
        return beta


class ABDiffusionEncoder(Encoder):

    def __init__(self, code, totalt = 1.0, deltat = 0.1, amp_iters = 15, amp_lamda = 1, debug=False):
        Encoder.__init__(self, code, factor=np.sqrt(1-np.exp(-2*code.R)))
        self.totalt = totalt
        self.deltat = deltat
        self.debug = debug
        self.amp = AMPEncoder(code, iters=amp_iters, lamda=amp_lamda)

    def run(self, y):
        deltat, R, ai = self.deltat, self.code.R, self.amp.iters
        beta, theta, tausq, pterm = self.amp.run1_init(y)
        t0 = np.exp(2*R)-1
        z = y*t0*(1+1/t0)
        num_iters = int(self.totalt/deltat)
        p_theta = np.zeros(num_iters*ai)
        p_tausq = np.zeros(num_iters*ai)
        for k in range(num_iters):
            t = t0 + k * deltat
            self.amp.factor = 1
            self.amp.totalp = 1 + 1/t
            beta, theta, tausq, cterm, dbg_theta, dbg_tausq = self.amp.debug_run1_ab(z/t, beta, theta, tausq, pterm)
            p_theta[(k*ai):((k+1)*ai)] = dbg_theta
            p_tausq[(k*ai):((k+1)*ai)] = dbg_tausq
            pterm += deltat * cterm
            z = z + deltat * (self.code.A @ beta) + np.sqrt(deltat) * np.random.randn(self.code.n)
        t = t0 + num_iters*deltat
        beta, _, _, _ = self.amp.run1_ab(z/t, beta, theta, tausq, pterm)
        if self.debug != False:
            plt.plot(range(num_iters*ai), p_theta, label='$||\\theta^t||^2/n$')
            plt.plot(range(num_iters*ai), p_tausq, label='$\\tau_t^2$')
            plt.title('AB Diffusion iterations')
            plt.grid()
            plt.legend()
            plt.show()
        return beta

    
