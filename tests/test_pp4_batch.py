import unittest
from types import SimpleNamespace
from fluxmoe.pp4_batch import generate_batch


class BatchTests(unittest.TestCase):
    def setup_llm(self, corrupt=False, enqueue_error=False):
        events=[];paused=False
        def utility(name,*args):
            nonlocal paused
            events.append((name,*args))
            if name=='pause_scheduler':paused=True
            elif name=='resume_scheduler':paused=False
            else:return paused
        def enqueue(*args,**kwargs):
            self.assertTrue(paused);events.append(('enqueue',))
            if enqueue_error:raise ValueError('tokenization failed')
            return ['a','b','c']
        def wait(**kwargs):
            self.assertFalse(paused);events.append(('wait',))
            return [SimpleNamespace(request_id=x)for x in ('a','b','z'if corrupt else'c')]
        llm=SimpleNamespace(llm_engine=SimpleNamespace(has_unfinished_requests=lambda:False,
            engine_core=SimpleNamespace(call_utility=utility)),enqueue=enqueue,wait_for_completion=wait)
        return llm,events

    def test_all_requests_enqueued_while_paused_then_drained(self):
        llm,events=self.setup_llm();self.assertEqual(len(generate_batch(llm,['x']*3,None)),3)
        self.assertEqual([x[0]for x in events],['pause_scheduler','is_scheduler_paused','enqueue','is_scheduler_paused','resume_scheduler','wait'])
        self.assertEqual(events[0],('pause_scheduler','keep',False))

    def test_ownership_corruption_rejected(self):
        llm,_=self.setup_llm(corrupt=True)
        with self.assertRaisesRegex(RuntimeError,'ownership'):generate_batch(llm,['x']*3,None)

    def test_frontend_failure_resumes_scheduler(self):
        llm,events=self.setup_llm(enqueue_error=True)
        with self.assertRaises(ValueError):generate_batch(llm,['x']*3,None)
        self.assertEqual(events[-1],('resume_scheduler',))
