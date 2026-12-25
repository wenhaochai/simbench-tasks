"""loads the compiled library that fits this processor"""
import ctypes,os
_h=os.path.dirname(os.path.abspath(__file__))
def load(name):
    try:v3=all(f in open('/proc/cpuinfo').read().split() for f in('avx2','fma','bmi2'))
    except OSError:v3=False
    if os.environ.get('PEAS_BASE'):v3=False
    return ctypes.CDLL(os.path.join(_h,f"lib{name}{'' if v3 else '_base'}.so"))
