"""Run with python3; fixtures exercise package discovery without compiling GTSAM."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class GtsamDiscoveryTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.helper = Path(__file__).resolve().parents[1] / 'SwiftGtsam.cmake'
        for prefix in ['first', 'second']:
            for package, target in [('GTSAM', 'gtsam'), ('GTSAM_UNSTABLE', 'gtsam_unstable')]:
                folder = self.root / prefix / 'lib/cmake' / package
                folder.mkdir(parents=True)
                (folder / (package + 'Config.cmake')).write_text(
                    f'if(NOT TARGET {target})\n'
                    f'  add_library({target} INTERFACE IMPORTED)\nendif()\n')
        (self.root / 'CMakeLists.txt').write_text(
            'cmake_minimum_required(VERSION 3.0)\nproject(GtsamProbe NONE)\n'
            f'include("{self.helper}")\nswift_find_gtsam()\n'
            'if(NOT "${SWIFT_HAVE_GTSAM}" STREQUAL "${EXPECTED}")\n'
            '  message(FATAL_ERROR "Unexpected GTSAM availability")\nendif()\n')

    def tearDown(self):
        self.temporary.cleanup()

    def configure(self, *options):
        return subprocess.run(
            ['cmake', '-S', str(self.root), '-B', str(self.root / 'build'), *options],
            text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def package(self, prefix, name):
        return str(self.root / prefix / 'lib/cmake' / name)

    def test_matching_explicit_packages(self):
        result = self.configure('-DEXPECTED=TRUE',
                                '-DGTSAM_DIR=' + self.package('first', 'GTSAM'),
                                '-DGTSAM_UNSTABLE_DIR=' + self.package('first', 'GTSAM_UNSTABLE'))
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_unstable_is_discovered_beside_core(self):
        result = self.configure('-DEXPECTED=TRUE',
                                '-DGTSAM_DIR=' + self.package('first', 'GTSAM'))
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_mixed_installations_are_rejected(self):
        result = self.configure('-DEXPECTED=TRUE',
                                '-DGTSAM_DIR=' + self.package('first', 'GTSAM'),
                                '-DGTSAM_UNSTABLE_DIR=' + self.package('second', 'GTSAM_UNSTABLE'))
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertIn('must use the same installation', result.stdout)

    def test_core_build_with_gtsam_disabled(self):
        result = self.configure('-DEXPECTED=FALSE', '-DCMAKE_DISABLE_FIND_PACKAGE_GTSAM=ON')
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_core_build_with_unstable_missing(self):
        folder = self.root / 'first/lib/cmake/GTSAM_UNSTABLE'
        (folder / 'GTSAM_UNSTABLEConfig.cmake').unlink()
        result = self.configure('-DEXPECTED=FALSE',
                                '-DGTSAM_DIR=' + self.package('first', 'GTSAM'))
        self.assertEqual(result.returncode, 0, result.stdout)


if __name__ == '__main__':
    unittest.main()
