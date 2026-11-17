"""Read the driver loading mode after CUDA initialization; never configure it."""
import ctypes
import os

def module_loading_mode():
    library=ctypes.CDLL('libcuda.so.1')
    function=library.cuModuleGetLoadingMode
    function.argtypes=[ctypes.POINTER(ctypes.c_int)]
    function.restype=ctypes.c_int
    value=ctypes.c_int()
    status=function(ctypes.byref(value))
    if status!=0:raise RuntimeError(f'cuModuleGetLoadingMode failed: {status}; call only after CUDA initialization')
    if value.value not in(1,2):raise RuntimeError('unknown CUDA module loading enum')
    return dict(driver_mode_code=value.value,driver_mode={1:'EAGER',2:'LAZY'}[value.value],
        requested=os.environ.get('CUDA_MODULE_LOADING'),data_loading_requested=os.environ.get('CUDA_MODULE_DATA_LOADING'))
