"""DP-SGD noise calibration and RDP accounting using dp-accounting (bundled with TF Privacy)."""
from __future__ import annotations
import math


def _accountant_epsilon(sample_rate, noise_multiplier, steps, delta):
    try:
        from dp_accounting import dp_event, rdp
        orders=[1.25,1.5,1.75,2.,3.,4.,5.,8.,10.,16.,20.,32.,64.,128.,256.]
        accountant=rdp.RdpAccountant(orders)
        event=dp_event.PoissonSampledDpEvent(float(sample_rate),dp_event.GaussianDpEvent(float(noise_multiplier)))
        accountant.compose(event,count=int(steps))
        return float(accountant.get_epsilon(float(delta)))
    except Exception as e:
        raise RuntimeError(f"Could not calculate DP privacy budget using dp-accounting: {e}") from e


def calibrate_noise(target_epsilon, delta, sample_rate, steps):
    """Binary-search sigma for a conservative target under Poisson-subsampled Gaussian RDP accounting."""
    if not 0 < delta < 1: raise ValueError("delta must be between 0 and 1")
    if steps < 1: raise ValueError("steps must be positive")
    lo,hi=0.05,100.0
    for _ in range(55):
        mid=(lo+hi)/2
        eps=_accountant_epsilon(sample_rate,mid,steps,delta)
        if eps > target_epsilon: lo=mid
        else: hi=mid
    achieved=_accountant_epsilon(sample_rate,hi,steps,delta)
    return {"noise_multiplier":hi,"achieved_epsilon_estimate":achieved,"delta":delta,"sample_rate":sample_rate,"accounted_steps":steps,"accountant":"RDP Poisson-subsampled Gaussian; verify assumptions before publication"}
