"""
Compute the SemLA adapter descriptors for ACDC (5 weather conditions): for each condition, the mean CLIP ViT-L/14 image embedding
over the training images of that condition (the same images its adapter is trained on).
These descriptors are used to retrieve adapters by every method in the paper.
Saved in LISA/embeddings/openai_vit_l/acdc/<condition>/train/semla/embeddings.npz.
Conditions that already have a descriptor are skipped, so an interrupted run can simply be restarted.

Run from the repository root:
    python -m scripts.compute_embeddings_acdc                          # all 5 conditions
    python -m scripts.compute_embeddings_acdc --conditions fog night   # some conditions
"""
import argparse
import os

from LISA.configs import Configs
from LISA.LISA import LISA
from LISA.models.models_types import CLIP
from LISA.orchestrators.semla_embeddings_orchestrator import SemLAEmbeddingsOrchestrator
from LISA.datasets.acdc.acdc_dataset import ACDCDataset
from LISA.datasets.object_categories import ObjectCategories, OCWrapper

CONDITIONS = ['clear', 'snow', 'night', 'fog', 'rain']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--conditions', nargs='+', default=CONDITIONS, choices=CONDITIONS, help='Weather conditions (default: all)')
args = parser.parse_args()

lisa = LISA(adapters_path=Configs.ADAPTERS_PATH, results_path=Configs.RESULTS_PATH, embeddings_path=Configs.EMBEDDINGS_PATH)

for i, condition in enumerate(args.conditions):
    save_path = os.path.join(Configs.EMBEDDINGS_PATH, CLIP.OPENAI_ViTL.value, 'acdc', condition, 'train', SemLAEmbeddingsOrchestrator.ORCHESTRATOR_TYPE(), 'embeddings.npz')
    if os.path.exists(save_path):
        print(f'{i + 1} of {len(args.conditions)} -- Skipping {condition}, descriptor already exists', flush=True)
        continue
    print(f'{i + 1} of {len(args.conditions)} -- Compute descriptor for {condition}', flush=True)

    dataset = ACDCDataset(train_weather_condition=condition, train_split='train', test_weather_condition=condition, test_split='val', categories=OCWrapper(ObjectCategories.CITYSPACES))
    lisa.compute_embeddings(model_type=CLIP.OPENAI_ViTL, dataset=dataset, embeddings_orchestrator_cls=SemLAEmbeddingsOrchestrator)
