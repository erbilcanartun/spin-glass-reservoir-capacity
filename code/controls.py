"""Controls: sampling noise, feature transform, standard feature families and sharp Poisson steps.

sample_pool: six measurement pools of 32768 couplings (seeds [91, 0, 1, 32768, seed], seed 0..5;
  T0 = 0.3, eps = 0.1, N = 8192 inputs, generations 1..24) with features tanh(K) and tanh(K/2) (same
  zeros, half the slope at each zero). Capacity at fixed read-out noise s = 0.2 and under sampling
  noise with R = 25, 100, 400 samples of the end-spin product, C = tr[(G + D/R)^+ G],
  D = diag <1 - f^2>, for M = 64, 256, 1024 (disjoint blocks of the first 1024 members, averaged).
  The fixed-noise capacities of tanh(K) equal the stored ones of capacity_comparison.py
  (asserted to rtol 1e-7).
families: Walsh and cosine features (M = 1024, s = 0.05) without and with a common input error
  r = 0.01, 0.03, relative to the channel ceiling; random cosine features and their signs
  (seeds [601, seed], 4 seeds). Two numerical identities are printed: the Walsh capacity without
  input error equals M / (1 + s^2) to 1e-8, and the Gaussian cosine capacity agrees with its
  continuum sum to 0.1 % on the quadrature grid.
sharp: sharp Poisson step features (seeds [602, Z index, seed], 8 seeds), M = 1024, s = 0.8,
  Z = 0.2, 0.4, 0.8, 1.6: capacity, its ratio to sqrt(ZM)/s, and the log slopes between adjacent Z
  (printed together with whether each lies in [0.4, 0.6]).

Writes ../results/controls.npz (samples: pool, transform, generation, M, [s = 0.2, R = 25, 100, 400];
sharp: Z, seed). Needs ../results/capacity_comparison.npz. Run from this folder with
VECLIB_MAXIMUM_THREADS=1 (three worker processes):
    python controls.py | tee ../results/controls_log.txt
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.linalg import hadamard
import hsg

OUT = Path("../results")
N = 8192
MS = (64, 256, 1024)
REPEATS = np.array([25, 100, 400])
DEPTH = 24


def sample_pool(seed):
    # Axis 0 is the feature transform: full or half-strength coupling
    # (same zeros and sign pattern, rounder transitions).
    grams = np.zeros((2, DEPTH, 1024, 1024))
    sums = np.zeros((2, DEPTH, 1024))
    deficits = np.zeros_like(sums)
    x = -1 + (2*np.arange(N)+1)/N
    def visit(gen, offset, k):
        for i, scale in enumerate((1., .5)):
            f = np.tanh(scale*k[:, :1024])
            grams[i, gen-1] += f.T @ f
            sums[i, gen-1] += f.sum(axis=0)
            deficits[i, gen-1] += ((1-f)*(1+f)).sum(axis=0)
    hsg.pool_columns([91,0,1,32768,seed], 32768, DEPTH, .3*(1+.1*x), visit, 61)
    out = np.zeros((2, DEPTH, len(MS), 4))
    for i in range(2):
        for g in range(DEPTH):
            mu = sums[i,g]/N
            cov = grams[i,g]/N - np.outer(mu,mu)
            d = deficits[i,g]/N
            for im,m in enumerate(MS):
                for low in range(0,1024,m):
                    sl = slice(low,low+m)
                    block = cov[sl,sl]
                    ev = np.maximum(np.linalg.eigvalsh(block),0)
                    out[i,g,im,0] += np.sum(ev/(ev+.2**2))
                    # Whiten by D=diag(<1-f^2>); noise eigenvalues now equal 1/R.
                    # A feature with exactly zero D is deterministic at all inputs.
                    # Use the direct pseudoinverse in this degenerate case.
                    if np.min(d[sl]) < 1e-10:
                        for j,r in enumerate(REPEATS,1):
                            v, u = np.linalg.eigh(block+np.diag(d[sl]/r))
                            keep = v > m*np.finfo(float).eps*v[-1]
                            basis = u[:,keep]
                            out[i,g,im,j] += np.sum((basis*(block@basis)).sum(axis=0)/v[keep])
                    else:
                        sd = np.sqrt(d[sl])
                        ev = np.maximum(np.linalg.eigvalsh(block/sd[:,None]/sd[None,:]),0)
                        out[i,g,im,1:] += np.sum(ev[:,None]/(ev[:,None]+1/REPEATS),axis=0)
                out[i,g,im] /= 1024//m
    return out


def families():
    m, s, pad = 1024,.05,1024
    x = -1+(2*np.arange(-pad,N+pad)+1)/N
    idx = np.clip(np.floor((x+1)*1024).astype(int),0,2047)
    k = np.pi*np.arange(1,m+1)/2
    for name in ("Walsh","cosine"):
        f = (hadamard(2048,dtype=np.int8)[1:m+1,idx].T if name=="Walsh"
             else np.cos((x[:,None]+1)*k))
        clean = hsg.noisy_capacity(f[pad:pad+N],s)[0]
        print(name,"C(0)",clean,flush=True)
        nt = hsg.NoisyTemperature(f,pad)
        for r in (.01,.03):
            gp,b = nt.moments(hsg.noise_weights(r,2/N))
            c = hsg.noise_capacity_blocks(gp,b,[m],[s])[0].item()
            print(name,r,c,c/hsg.precision_bound(r,N),flush=True)
            if name=="cosine":
                exact = np.exp(-(k*r)**2).sum()/(1+2*s*s)
                print("cosine quadrature identity",abs(c/exact-1)<.001,flush=True)
        if name=="Walsh":
            print("Walsh identity",abs(clean-m/(1+s*s))<1e-8)
    x = x[pad:pad+N]
    pairs = []
    for seed in range(4):
        rng = np.random.default_rng([601,seed])
        f = np.cos(x[:,None]*rng.normal(0,100,m)+rng.uniform(0,2*np.pi,m))
        pairs.append([hsg.noisy_capacity(a,.2)[0] for a in (f,np.sign(f))])
    print("cosine, signed cosine: mean and pool SE",np.mean(pairs,0),np.std(pairs,0,ddof=1)/2)


def sharp():
    m,s = 1024,.8
    zs = [.2,.4,.8,1.6]
    x = -1+(2*np.arange(N)+1)/N
    caps = np.zeros((len(zs),8))
    for iz,z in enumerate(zs):
        for seed in range(8):
            rng = np.random.default_rng([602,iz,seed])
            columns = []
            for count in rng.poisson(z,m):
                if count:  # constant columns vanish on centering
                    crossings = np.sort(rng.uniform(-1,1,count))
                    columns.append(1.-2*(np.searchsorted(crossings,x)%2))
            caps[iz,seed] = hsg.noisy_capacity(np.column_stack(columns),s)[0]
    avg = caps.mean(axis=1)
    slope = np.diff(np.log2(avg))
    print("sharp: Z, C, SE, ratio to sqrt(ZM)/s",np.column_stack([zs,avg,caps.std(axis=1,ddof=1)/np.sqrt(8),avg*s/np.sqrt(np.array(zs)*m)]))
    print("sharp slopes",slope,"in band",np.all((slope>=.4)&(slope<=.6)))
    return caps


if __name__=="__main__":
    with ProcessPoolExecutor(3) as workers:
        jobs = [workers.submit(sample_pool,seed) for seed in range(6)]
        families()
        steps = sharp()
        samples = np.array([job.result() for job in jobs])
    with np.load(OUT/"capacity_comparison.npz") as ref:
        np.testing.assert_allclose(samples[:,0,:,:,0],ref["caps_seed_T0.3"][:,1,:,:,2],rtol=1e-7)
    np.savez_compressed(OUT/"controls.npz",samples=samples,sharp=steps)
    for n in (8,12,16,20,24):
        print("n",n,"mean over six pools; rows M=64,256,1024; columns s=.2, R=25,100,400")
        for i in (0,1):
            print("coupling scale",(1,.5)[i],samples[:,i,n-1].mean(axis=0).round(3))
