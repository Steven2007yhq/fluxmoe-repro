"""CPU-only driver-call transport/error fixtures, no driver initialization."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from fluxmoe.cuda_module_mode import module_loading_mode

class Function:
    def __init__(self,mode,status=0):self.mode=mode;self.status=status
    def __call__(self,pointer):pointer._obj.value=self.mode;return self.status

class ModeTests(unittest.TestCase):
    def test_actual_eager_enum_is_observed(self):
        with patch('ctypes.CDLL',return_value=NS(cuModuleGetLoadingMode=Function(1))):
            self.assertEqual(module_loading_mode()['driver_mode'],'EAGER')
    def test_lazy_is_not_reported_eager(self):
        with patch('ctypes.CDLL',return_value=NS(cuModuleGetLoadingMode=Function(2))):
            self.assertEqual(module_loading_mode()['driver_mode'],'LAZY')
    def test_driver_error_and_unknown_enum_rejected(self):
        for mode,status in [(1,3),(99,0)]:
            with self.subTest(mode=mode,status=status),patch('ctypes.CDLL',return_value=NS(cuModuleGetLoadingMode=Function(mode,status))):
                with self.assertRaises(RuntimeError):module_loading_mode()

if __name__=='__main__':unittest.main()
