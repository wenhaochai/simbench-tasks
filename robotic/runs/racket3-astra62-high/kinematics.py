"""Recover actuator kinematics from the recorded, time-averaged channels."""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.sparse import diags


def recover(samples, width=5.32, regularizer=.002):
    if len(samples) < 5:
        return samples.copy()
    # Integral of the hat basis over one sampling aperture. The common notch
    # in the measured finger and wrist spectra gives the averaging interval.
    half = width/2
    offsets = np.arange(-int(np.ceil(half+.5)),int(np.ceil(half+.5))+1)
    def integral(t):
        return .5*np.maximum(t+1,0)**2-np.maximum(t,0)**2+.5*np.maximum(t-1,0)**2
    weights = (integral(half-offsets)-integral(-half-offsets))/width
    pad=9
    obs=np.pad(samples,((pad,pad),(0,0)),mode='edge')
    n=len(obs)
    A=diags(weights,offsets,shape=(n,n),format='csr')
    A=diags(1/np.asarray(A.sum(1)).ravel())@A
    D=diags([1.,-2.,1.],[0,1,2],shape=(n-2,n),format='csr')
    normal=A.T@A+regularizer*(D.T@D)
    band=np.zeros((2*max(offsets)+1,n))
    for k in range(len(band)):
        band[k,:n-k]=normal.diagonal(-k)
    return solveh_banded(band,A.T@obs,lower=True)[pad:-pad]
