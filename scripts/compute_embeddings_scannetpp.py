"""
Compute the SemLA adapter descriptors for ScanNet++ (906 scenes): for each scene, the mean CLIP ViT-L/14 image embedding
over the training images of that scene (the same images its adapter is trained on).
These descriptors are used to retrieve adapters by every method in the paper.
Saved in LISA/embeddings/openai_vit_l/scannetpp/<scene>/iphone/semla/embeddings.npz.
Scenes that already have a descriptor are skipped, so an interrupted run can simply be restarted.

Run from the repository root:
    python -m scripts.compute_embeddings_scannetpp                               # all scenes
    python -m scripts.compute_embeddings_scannetpp --envs 0a5c013435 37562e7f48  # some scenes
"""
import argparse
import os

from LISA.configs import Configs
from LISA.LISA import LISA
from LISA.models.models_types import CLIP
from LISA.orchestrators.semla_embeddings_orchestrator import SemLAEmbeddingsOrchestrator
from LISA.datasets.scannetpp.scannetpp_dataset import ScannetppDataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--envs', nargs='+', default=Configs.SCANNETPP_SCENE_NAMES, help='ScanNet++ scenes (default: all 906)')
args = parser.parse_args()

lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

for i, scene in enumerate(args.envs):
    save_path = os.path.join(Configs.EMBEDDINGS_PATH, CLIP.OPENAI_ViTL.value, 'scannetpp', scene, 'iphone', SemLAEmbeddingsOrchestrator.ORCHESTRATOR_TYPE(), 'embeddings.npz')
    if os.path.exists(save_path):
        print(f'{i + 1} of {len(args.envs)} -- Skipping {scene}, descriptor already exists', flush=True)
        continue
    print(f'{i + 1} of {len(args.envs)} -- Compute descriptor for {scene}', flush=True)

    # Descriptor from the iPhone frames, the sensor the adapters are trained on
    dataset = ScannetppDataset(env=scene, train_sensor_type='iphone', test_sensor_type='dslr', categories=OCWrapper(ObjectCategories.SCANNETPP_TOP_100))
    lisa.compute_embeddings(model_type=CLIP.OPENAI_ViTL, dataset=dataset, embeddings_orchestrator_cls=SemLAEmbeddingsOrchestrator)
