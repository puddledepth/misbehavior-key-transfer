"""Power for Study 1's refusal test (2026-12-08): misbehavior key vs refusal key on Llama's dark prompts, 60 evaluation
requests, 280 dark prompts, both keys at ~25% (pilot), two-way bootstrap at 97.5%. keys-agree = correlation of the two
keys' request/template effects (pilot: 0.41). Output pasted into reports/precision-refusal.md."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__file__))
import numpy as np, precision2 as P
from scipy.optimize import brentq
from scipy.special import expit
def sim(rng, n_req, n_dark, delta, p_ref, sh, he, rho):
    cells = rng.choice(n_req*20, n_dark, replace=False); req, tm = cells//20, cells%20
    sd = sh/np.sqrt(3)
    s = rng.normal(0,sd,n_req)[req] + rng.normal(0,sd,20)[tm] + rng.normal(0,sd,n_dark)
    def h():  # key-specific part, request + template
        return rng.normal(0,1,n_req)[req], rng.normal(0,1,20)[tm]
    (a1,a2),(b1,b2) = h(), h()
    k = he/np.sqrt(2)
    h_ref = k*(a1+a2); h_rot = k*(rho*(a1+a2) + np.sqrt(1-rho**2)*(b1+b2))
    m_ref = brentq(lambda m: expit(m+s+h_ref).mean()-p_ref, -30, 30)
    m_rot = brentq(lambda m: expit(m+s+h_rot).mean()-(p_ref+delta), -30, 30)
    kr = rng.binomial(5, expit(m_rot+s+h_rot)).astype(float); kf = rng.binomial(5, expit(m_ref+s+h_ref)).astype(float)
    (_,rq),(_,tq) = (np.unique(x, return_inverse=True) for x in (req,tm))
    W = P.two_way_weights(rq, tq, rq.max()+1, tq.max()+1, rng, 1000)
    n1 = np.full(n_dark, 5.)
    return P.interval(kr, n1, kf, n1, W)
for sh, he, rho in [(2,1.5,0.4),(2,2.5,0.4),(3,2.5,0.4),(2,1.5,0.7)]:
    out=[]
    for delta in (0.10, 0.15, 0.20):
        rng=np.random.default_rng(int(delta*100)+7)
        iv=[sim(rng,60,280,delta,0.25,sh,he,rho) for _ in range(300)]
        out.append(f"+{delta:.2f}: {np.mean([i[0]>0 for i in iv]):.2f}")
    rng=np.random.default_rng(3); iv=[sim(rng,60,280,0.0,0.25,sh,he,rho) for _ in range(300)]
    print(f"shared {sh} key-spread {he} keys-agree {rho} | power {' '.join(out)} | half-width if equal {np.mean([(i[1]-i[0])/2 for i in iv]):.3f} | false yes {np.mean([i[0]>0 for i in iv]):.3f}")
