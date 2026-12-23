"""Loads the compiled C code (engine.c, band.c): AVX2 build if the CPU has it, else the plain one; compiles the source if neither loads."""
import os,ctypes,subprocess,tempfile
H=os.path.dirname(os.path.abspath(__file__))
def load():
    try: fl=open('/proc/cpuinfo').read()
    except OSError: fl=''
    for so in (['libsim_v3.so'] if ' avx2 ' in fl and ' fma ' in fl and ' bmi2 ' in fl else [])+['libsim.so']:
        try: return ctypes.CDLL(os.path.join(H,so))
        except OSError: pass
    o=os.path.join(tempfile.mkdtemp(),'libsim.so')
    subprocess.check_call(['cc','-O3','-ffast-math','-shared','-fPIC',os.path.join(H,'engine.c'),os.path.join(H,'band.c'),'-o',o,'-lm']);return ctypes.CDLL(o)
