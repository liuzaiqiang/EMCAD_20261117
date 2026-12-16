"""Configuration regression on every branch without torch import."""
import argparse
import unittest
from lib.ddxx_options import add_ddxx_options, finalize_ddxx_train, restore_ddxx_test, ddxx_kwargs, DEFAULTS
from lib.ddxx_variant import VARIANT

def parse(*argv):
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,default=2222)
    add_ddxx_options(p)
    return p.parse_args(argv)
class TestOptions(unittest.TestCase):
    def test_baseline(self):
        for args in (parse(),parse("--use_module1","0","--use_module2","0")):
            args=finalize_ddxx_train(args)
            self.assertEqual(vars(args),{"seed":2222})
            self.assertEqual(ddxx_kwargs(args),{})
            restore_ddxx_test(parse(),vars(args))
    def test_switch_matrix(self):
        for a,b in ((1,0),(0,1),(1,1)):
            args=finalize_ddxx_train(parse("--use_module1",str(a),"--use_module2",str(b),"--module1_width","12"))
            self.assertEqual(args.ddxx_variant,VARIANT)
            test=parse()
            restore_ddxx_test(test,vars(args))
            self.assertEqual(ddxx_kwargs(args),ddxx_kwargs(test))
            with self.assertRaises(ValueError):
                restore_ddxx_test(parse("--use_module1",str(1-a)),vars(args))
            wrong=dict(vars(args),ddxx_variant="wrong")
            with self.assertRaises(ValueError):
                restore_ddxx_test(parse(),wrong)
    def test_invalid(self):
        with self.assertRaises(ValueError):
            finalize_ddxx_train(parse("--module1_gain","nan"))
        with self.assertRaises(ValueError):
            finalize_ddxx_train(parse("--module1_window","4"))
if __name__=="__main__":
    unittest.main()
