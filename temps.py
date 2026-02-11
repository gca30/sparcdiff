
    # def run1_init(self, y) -> tuple[beta_t, y_t, float, y_t]:
    #     N, n = self.code.N, self.code.n
    #     beta = np.zeros(N)
    #     theta = np.copy(y)
    #     tausq = 1
    #     pterm = np.zeros(n)
    #     return beta, theta, tausq, pterm

    # def run1_ab(self, y, beta, theta, tausq, pterm) -> tuple[beta_t, y_t, float, y_t]:
    #     N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
    #     cterm = None
    #     P = self.factor**2
    #     sigmasq = self.totalp - P
    #     for t in range(self.iters):
    #         s = (self.lamda**beta - 1) + beta + A.T @ theta
    #         nbeta = self.denoiser(s, tausq)
    #         cterm = theta/tausq * (P - np.sum(nbeta**2)/n)
    #         ntheta = y - A @ nbeta + cterm - pterm
    #         ntausq = sigmasq + P*(1 - self.se_term(tausq))
    #         theta = ntheta; beta = nbeta; tausq = ntausq
    #     return beta, theta, tausq, cterm

    # def debug_run1_ab(self, y, beta, theta, tausq, pterm):
    #     N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
    #     cterm = None
    #     P = self.factor**2
    #     sigmasq = self.totalp - P
    #     dbg_theta = np.zeros(self.iters)
    #     dbg_tausq = np.zeros(self.iters)
    #     for t in range(self.iters):
    #         s = (self.lamda**beta - 1) + beta + A.T @ theta
    #         nbeta = self.denoiser(s, tausq)
    #         cterm = theta/tausq * (P - np.sum(nbeta**2)/n)
    #         ntheta = y - A @ nbeta + cterm - pterm
    #         ntausq = sigmasq + P*(1 - self.se_term(tausq))
    #         dbg_theta[t] = np.mean(theta**2)
    #         dbg_tausq[t] = tausq
    #         theta = ntheta; beta = nbeta; tausq = ntausq
    #     return beta, theta, tausq, cterm, dbg_theta, dbg_tausq

    # def run1_b(self, y, dk, z, beta, theta, tausq, pterm) -> tuple[beta_t, y_t, float, y_t]:
    #     # N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
    #     # cterm = None
    #     # P = self.factor**2
    #     # sigmasq = self.totalp - P
    #     # for t in range(self.iters):
    #     #     s = (lamda**beta - 1) + beta + A.T @ theta
    #     #     # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
    #     #     nbeta = self.denoiser((s + z*tausq)/(1 + ntausq*dk), tausq)
    #     #     cterm = theta/tausq * (P - np.sum(self.denoiser(s, tausq)**2)/n)
    #     #     ntheta = y - A @ nbeta + cterm - pterm
    #     #     ntausq = sigmasq + P*(1 - self.se_term(tausq/(1+tausq*dk)))
    #     #     # combined var: 1/(1/tausq+dk) = tausq/(1+dk*tausq)
    #     #     theta = ntheta; beta = nbeta; tausq = ntausq
    #     # return beta, theta, tausq, cterm
    #     N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
    #     cterm = None
    #     P = self.factor**2
    #     sigmasq = self.totalp - P
    #     for t in range(self.iters):
    #         s = (lamda**beta - 1) + beta + A.T @ theta
    #         # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
    #         nbeta = self.denoiser(s + z*tausq, tausq)
    #         cterm = theta/tausq * (P - np.sum(self.denoiser(s, tausq)**2)/n)
    #         ntheta = y - A @ nbeta + cterm/(1 + tausq*dk) - pterm
    #         cterm = cterm/self.code.alpha*dk * (P - np.sum(nbeta**2)/n)
    #         ntausq = sigmasq + P*(1 - self.se_term(tausq/(1+tausq*dk)))
    #         theta = ntheta; beta = nbeta; tausq = ntausq
    #     return beta, theta, tausq, cterm

    # def debug_run1_b(self, y, dk, z, beta, theta, tausq, pterm):
    #     N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
    #     cterm = None
    #     P = self.factor**2
    #     sigmasq = self.totalp - P
    #     dbg_theta = np.zeros(self.iters)
    #     dbg_tausq = np.zeros(self.iters)
    #     for t in range(self.iters):
    #         s = (lamda**beta - 1) + beta + A.T @ theta
    #         # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
    #         nbeta = self.denoiser(s + z*tausq, tausq)
    #         cterm = theta/tausq * (P - np.sum(self.denoiser(s, tausq)**2)/n)
    #         ntheta = y - A @ nbeta + cterm/(1 + tausq*dk) - pterm
    #         cterm = cterm/self.code.alpha*dk * (P - np.sum(nbeta**2)/n)
    #         ntausq = sigmasq + P*(1 - self.se_term(tausq/(1+tausq*dk)))
    #         dbg_theta[t] = np.mean(theta**2)
    #         dbg_tausq[t] = tausq
    #         theta = ntheta; beta = nbeta; tausq = ntausq
    #     return beta, theta, tausq, cterm, dbg_theta, dbg_tausq

    # def run1_m(self, ngamma, beta, theta, tausq, pterm, sterm, rhokappa, rho0, omegaterm):
    #     N, lamda, A, n = self.code.N, self.lamda, self.code.A, self.code.n
    #     P = self.factor**2
    #     sigmasq = self.totalp - P
    #     cterm = None
    #     omegasq = None
    #     # sterm is sum_k delta_k/rhokappa beta^kT
    #     # pterm is sum_k delta_k/rhokappa theta^kT-1/n E[div eta...] 
    #     # omegaterm is \sum delta_k^2/rhokappa^2 omegasq_kT
    #     for t in range(self.iters):
    #         s = (lamda**beta - 1) + beta + A.T @ theta - sterm
    #         # nbeta = self.denoiser((s + z*ntausq)/(1 + ntausq*dk), tausq/(1+tausq*dk))
    #         nbeta = self.denoiser(s*rhokappa/rho0, tausq*(rhokappa/rho0)**2)
    #         cterm = (rho0/rhokappa)**2 * theta/tausq * (P - np.sum(nbeta**2)/n)
    #         ntheta = ngamma - A @ nbeta + cterm - pterm
    #         omegasq = P*(1 - self.se_term(tausq*(rhokappa/rho0)**2))
    #         ntausq = omegasq + (rho0**2*sigmasq + rhokappa-rho0)/rhokappa**2 + omegaterm
    #         theta = ntheta; beta = nbeta; tausq = ntausq
    #     return beta, theta, tausq, cterm, omegasq