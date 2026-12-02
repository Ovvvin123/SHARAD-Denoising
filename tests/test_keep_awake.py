"""The wake-request launcher runs the given module with its own arguments and restores sys.argv."""
import sys
import unittest
from unittest.mock import patch

from roi_training import keep_awake


class KeepAwakeTests(unittest.TestCase):
    def test_module_runs_as_main_with_its_arguments(self):
        seen = {}

        def fake(module, run_name, alter_sys):
            seen.update(module=module, run_name=run_name, alter_sys=alter_sys, argv=list(sys.argv))

        before = list(sys.argv)
        with patch('roi_training.keep_awake.runpy.run_module', side_effect=fake), \
                patch('builtins.print'):
            keep_awake.main(['some.module', '--epochs', '3'])
        self.assertEqual(seen, dict(module='some.module', run_name='__main__', alter_sys=True,
                                    argv=['some.module', '--epochs', '3']))
        self.assertEqual(sys.argv, before)

    def test_argv_is_restored_when_the_module_fails(self):
        before = list(sys.argv)
        with patch('roi_training.keep_awake.runpy.run_module', side_effect=RuntimeError('boom')), \
                patch('builtins.print'):
            with self.assertRaises(RuntimeError):
                keep_awake.main(['some.module'])
        self.assertEqual(sys.argv, before)

    def test_a_module_name_is_required(self):
        for arguments in ([], ['--epochs', '3']):
            with self.assertRaises(SystemExit):
                keep_awake.main(arguments)


if __name__ == '__main__':
    unittest.main()
