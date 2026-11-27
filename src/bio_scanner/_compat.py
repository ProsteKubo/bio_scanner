"""Route the original flat module names to their organized packages.

Only old names use this loader. Application code imports the new paths directly.
Both import spellings return the same module, so existing mocks and callers work.
"""
from importlib import import_module
from importlib.abc import Loader, MetaPathFinder
from importlib.util import spec_from_loader
from pathlib import Path
import sys

MODULES = {
    'detection': 'bio_scanner.core.detection',
    'hand_pose': 'bio_scanner.core.hand_pose',
    'fingertips': 'bio_scanner.core.fingertips',
    'partial_fingers': 'bio_scanner.core.partial_fingers',
    'regions': 'bio_scanner.core.regions',
    'pipeline': 'bio_scanner.core.pipeline',
    'enhancement': 'bio_scanner.quality.enhancement',
    'enhancement_study': 'bio_scanner.quality.enhancement_study',
    'texture': 'bio_scanner.quality.texture',
    'spectral': 'bio_scanner.quality.spectral',
    'nfiq2': 'bio_scanner.quality.nfiq2',
    'nfiq_search': 'bio_scanner.quality.nfiq_search',
    'download_model': 'bio_scanner.datasets.download_model',
    'download_benchmarks': 'bio_scanner.datasets.download_benchmarks',
    'download_hagrid_native': 'bio_scanner.datasets.download_hagrid_native',
    'download_coco_hands': 'bio_scanner.datasets.download_coco_hands',
    'local_hand_datasets': 'bio_scanner.datasets.local_hand_datasets',
    'benchmark': 'bio_scanner.evaluation.benchmark',
    'evaluate_hagrid': 'bio_scanner.evaluation.evaluate_hagrid',
    'full_11k': 'bio_scanner.evaluation.full_11k',
    'alignment_benchmark': 'bio_scanner.evaluation.alignment_benchmark',
    'fingertip_benchmark': 'bio_scanner.evaluation.fingertip_benchmark',
    'hagrid_native_audit': 'bio_scanner.evaluation.hagrid_native_audit',
    'hagrid_showcase': 'bio_scanner.evaluation.hagrid_showcase',
    'texture_audit': 'bio_scanner.evaluation.texture_audit',
    'nfiq2_audit': 'bio_scanner.evaluation.nfiq2_audit',
    'enhancement_audit': 'bio_scanner.evaluation.enhancement_audit',
    'contrast_calibration': 'bio_scanner.evaluation.contrast_calibration',
    'lighting_audit': 'bio_scanner.evaluation.lighting_audit',
    'light_direction_audit': 'bio_scanner.evaluation.light_direction_audit',
    'synthetic_vision': 'bio_scanner.evaluation.synthetic_vision',
    'web': 'bio_scanner.app.web',
    'rank': 'bio_scanner.app.rank',
    'study_summary': 'bio_scanner.app.study_summary',
}


class _LegacyLoader(Loader):
    def __init__(self, target):
        self.target = target

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        sys.modules[module.__name__] = import_module(self.target)

    def get_code(self, fullname):
        # Functions retain their real module names, including multiprocessing workers.
        source = (f"from importlib import import_module\n"
                  f"_module = import_module({self.target!r})\n"
                  "if __name__ == '__main__' and hasattr(_module, 'main'):\n"
                  "    _module.main()\n")
        return compile(source, f"<compatibility entry point {fullname}>", "exec")


class _LegacyFinder(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        destination = MODULES.get(fullname.removeprefix('bio_scanner.')) if fullname.startswith('bio_scanner.') else None
        if destination is not None:
            filename = Path(__file__).parent.joinpath(*destination.split('.')[1:]).with_suffix('.py')
            return spec_from_loader(fullname, _LegacyLoader(destination), origin=str(filename))
        return None


def install():
    if not any(isinstance(finder, _LegacyFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _LegacyFinder())
