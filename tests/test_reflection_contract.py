from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiment_utils import sha256_file
from roi_training.analyze_reflections import verify_inference_sources


class ReflectionContractTests(unittest.TestCase):
    def test_changed_or_missing_tiler_and_depth_code_fingerprints_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            names = ('model_unet.py', 'roi_training/prepare.py',
                     'roi_training/infer.py', 'roi_training/dataset.py')
            hashes = {}
            for name in names:
                path = root/name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('# original code\n', encoding='utf-8')
                hashes[name] = sha256_file(path)
            with patch('roi_training.analyze_reflections.ROOT', root):
                verify_inference_sources({'source_sha256': hashes})
                for name in ('roi_training/infer.py', 'roi_training/dataset.py'):
                    with self.subTest(dependency=name):
                        missing = {k: v for k, v in hashes.items() if k != name}
                        with self.assertRaisesRegex(ValueError, name.replace('.', r'\.')):
                            verify_inference_sources({'source_sha256': missing})
                        (root/name).write_text('# changed behavior\n', encoding='utf-8')
                        with self.assertRaisesRegex(ValueError, name.replace('.', r'\.')):
                            verify_inference_sources({'source_sha256': hashes})
                        (root/name).write_text('# original code\n', encoding='utf-8')


if __name__ == '__main__':
    unittest.main()
