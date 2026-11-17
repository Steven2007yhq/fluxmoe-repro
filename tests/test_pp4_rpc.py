"""CPU-only transport regression: public RPC arguments remain serializable."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS
from contextlib import contextmanager
from fluxmoe.integrations.pp4 import PP4WorkerExtension
from fluxmoe import pp4_validation

class RpcTests(unittest.TestCase):
    def test_validation_uses_only_named_worker_RPCs(self):
        tree=ast.parse(Path(pp4_validation.__file__).read_text())
        calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call)
               and isinstance(node.func,ast.Attribute) and node.func.attr=='collective_rpc']
        self.assertTrue(calls)
        for call in calls:
            self.assertIsInstance(call.args[0],ast.Constant)
            self.assertIsInstance(call.args[0].value,str)
            self.assertTrue(hasattr(PP4WorkerExtension,call.args[0].value))

    def test_bound_KV_methods_delegate_to_rank_local_worker(self):
        worker=PP4WorkerExtension()
        for name,implementation in [('fluxmoe_kv_start','install_pp4_kv_observers'),
                                    ('fluxmoe_kv_status','pp4_kv_status'),
                                    ('fluxmoe_kv_finish','remove_pp4_kv_observers')]:
            with self.subTest(method=name),patch('fluxmoe.pp4_kv_checks.'+implementation,return_value={'fixture':True})as fn:
                self.assertEqual(getattr(worker,name)(),{'fixture':True})
                fn.assert_called_once_with(worker)

    def test_terminal_interruption_exits_adapter_before_cleanup(self):
        events=[]
        class Adapter:
            _active=False;_failed=False
            @contextmanager
            def iteration(self):
                self._active=True
                try:yield self
                except BaseException:
                    self._failed=True;events.append('exception-fenced');raise
                finally:self._active=False
        adapter=Adapter()
        controller=NS(pager=NS(acquire=lambda layer:events.append(('acquire',layer))),adapter=adapter)
        worker=PP4WorkerExtension();worker.model_runner=NS(get_model=lambda:NS(_fluxmoe_controller=controller))
        def cleanup():
            self.assertFalse(adapter._active);self.assertTrue(adapter._failed)
            events.append('cleanup');return {'closed':True}
        worker.fluxmoe_close=cleanup
        result=worker.fluxmoe_interrupted_cleanup_probe()
        self.assertTrue(result['exception_observed'])
        self.assertEqual(events,[('acquire',0),'exception-fenced','cleanup'])

if __name__=='__main__':unittest.main()
