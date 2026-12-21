"""Exponents of the further models and two quantities of the reference model, from stored arrays only.

From ../results/models_statistics.npz (four pools of 2^18 members per model, seeds [61, model index,
pool]), for every model except d2, at the node T0: theta, the exponent of s_n, and zeta, the exponent of
the crossing rate nu = pK0 <|a|>, from the base-b logarithms of the ratios between adjacent generations
over the late steps (models_statistics.late_steps), averaged first within each pool and then across
pools. Printed per model: mean, standard error over the pools, mean over the earlier and over the later
half of the steps. Also printed: the dimension 1 + log2 3 of the (2, 3) lattice.
From ../results/capacity_comparison.npz (T0 = 0.3, six pools): for each M, the generations in the
domain of the closed form at eps = 0.1, s = 0.2; the mean Fano factor of the sign-change counts per cell
for 30 <= Z < 100 and the number of such cells.

Run from code/ (a few seconds):  python models_exponents.py
"""
import numpy as np
from models_statistics import late_steps

with np.load("../results/models_statistics.npz") as data:
    for i,(name,(b,p)) in enumerate(zip(data["names"],data["lattices"])):
        if name == "d2":
            continue
        lo, hi = late_steps(b)
        fields = [data["s"][i,:,:,3],data["pK0"][i,:,:,3]*data["absa"][i,:,:,3]]
        for label,field in zip(("theta","zeta"),fields):
            slopes = np.diff(np.log(field[:,lo:hi+1]),axis=1)/np.log(b)
            first,second = np.array_split(slopes,2,axis=1)
            pools = slopes.mean(axis=1)
            print(name,label,"mean, SE, early, late",*(f"{v:.5f}" for v in
                  (pools.mean(), pools.std(ddof=1)/np.sqrt(len(pools)),first.mean(),second.mean())))
print("(2,3) dimension",1+np.log2(3))
with np.load("../results/capacity_comparison.npz") as data:
    for i,m in enumerate(data["Ms"]):
        mask=data["dom_closed_T0.3"][1,:,i,2]
        print("domain of the closed form, eps = 0.1, s = 0.2, M =",m,"generations",np.where(mask)[0]+1)
    z = data["Z_T0.3"]
    fano = data["fano_T0.3"][(z>=30)&(z<100)]
    print("six pools: mean Fano factor per cell for 30 <= Z < 100", fano.mean(), "cells",len(fano))
