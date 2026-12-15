# When to Adapt: Multi-Signal Domain Shift Detection for Efficient Training-Free Adaptation in Open-Vocabulary Segmentation

Code to reproduce the experiments of the paper. Project page: https://micheleantonazzi.github.io/research/whentoadapt

The base model is SED-Large. Adapters are retrieved and merged SemLA-style: LoRA adapters indexed by CLIP ViT-L/14 descriptors, top-5, softmax weights over Euclidean distances. The multi-signal detector decides when adaptation is triggered.

- **Detector:** [LISA/domain_shift_detectors/multi_signal_detector.py](LISA/domain_shift_detectors/multi_signal_detector.py)
- **Signals:** [LISA/domain_shift_detectors/signals/](LISA/domain_shift_detectors/signals/): S1 `visual_change_signal.py`, S2 `adapter_drift_signal.py`, S3 `semantic_drift_signal.py`
- **Baselines:** zero-shot, entropy, DSS, periodic and per-frame SemLA, in the same folder

## 1. Installation

You need a Linux machine with a CUDA GPU and Python 3.12.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -U setuptools
pip install torch
pip install -e . --no-build-isolation             # installs LISA, SED and detectron2
pip install -e ./open_clip --no-build-isolation   # modified open_clip used by SED
```

Download the SED ConvNeXt-L checkpoint from the [SED repository](https://github.com/xb534/SED); it matches the config [convnextL_768.yaml](LISA/models/sed/config_files/convnextL_768.yaml). Save it as `LISA/models/sed/checkpoints/sed_large.pth`.

## 2. Datasets

Download the four datasets from their official websites: [ScanNet](http://www.scan-net.org), [ScanNet++](https://kaldir.vc.in.tum.de/scannetpp), [ACDC](https://acdc.vision.ee.ethz.ch) and [MUSES](https://muses.vision.ee.ethz.ch). The loaders read images and labels from uncompressed `.tar` archives, so each dataset has to be packed once, as described below.

### Paths

Put the datasets in one folder and set these variables before running any script:

```bash
export LISA_DATA_ROOT=/path/to/datasets     # contains scannet/, scannetpp/, acdc/ and muses/
export LISA_SCRATCH_PATH=/path/to/scratch   # absolute path on a fast local disk, where the archives are unpacked at run time
```

If a dataset is stored elsewhere, set its own variable: `LISA_SCANNET_PATH`, `LISA_SCANNETPP_PATH`, `LISA_ACDC_PATH` or `LISA_MUSES_PATH`. Without these variables, the code looks for the paths of our cluster, which do not exist on other machines.

The final layout is:

```
$LISA_DATA_ROOT/
  scannet/
    scannetv2-labels.combined.tsv
    scans/<scene>/color.tar                         0.jpg, 1.jpg, ...
    scans/<scene>/label-filt.tar                    0.png, 1.png, ...
  scannetpp/
    data/<scene>/iphone/rgb.mkv
    data/<scene>/iphone/semantics.tar               frame_000000.png, frame_000010.png, ...
    data/<scene>/dslr/resized_undistorted_images/   DSC00850.JPG, ...
    data/<scene>/dslr/semantics.tar                 DSC00850.png, ...
  acdc/
    rgb_anon/<condition>/{train,val,train_ref,val_ref}.tar      train/<sequence>/*.png, ...
    gt/<condition>/{train,val,train_ref,val_ref}.tar            train/<sequence>/*.png, ...
  muses/
    frame_camera/{train,val}/<weather>.tar          day/*.png, night/*.png
    gt_semantic/{train,val}/<weather>.tar           day/*.png, night/*.png
```

The right-hand column shows the paths inside each archive. They must match exactly. The commands below produce them.

### ScanNet

We use 707 scenes, listed in `scannet_scene_names` in [LISA/configs.py](LISA/configs.py) (first scan of each, `<scene>_00`). For each scene, download `<scene>.sens` and `<scene>_2d-label-filt.zip`, plus `scannetv2-labels.combined.tsv` once.

1. In every scene folder, extract all the color frames from the `.sens` file into `color/`, using the [SensReader](https://github.com/ScanNet/ScanNet/tree/master/SensReader/python) of ScanNet (`--export_color_images`). Then unzip the labels, which creates `label-filt/`.
2. Pack both folders:

```bash
cd $LISA_DATA_ROOT/scannet/scans
for scene in */; do
  tar -cf $scene/color.tar -C $scene/color .
  tar -cf $scene/label-filt.tar -C $scene/label-filt .
done
```

### ScanNet++

We use 906 scenes, listed in `scannetpp_scene_names` in [LISA/configs.py](LISA/configs.py). The iPhone video `rgb.mkv` and the DSLR folder `resized_undistorted_images` are used as they are released.

1. ScanNet++ has no ready-made 2D semantic labels: they must be rendered from the annotated meshes. We used [setup_scannetpp.py](https://github.com/micheleantonazzi/ros_visual_datasets/blob/main/datasets_setup_scripts/scannetpp/scripts/setup_scannetpp.py) from [ros_visual_datasets](https://github.com/micheleantonazzi/ros_visual_datasets), which is based on the [ScanNet++ toolkit](https://github.com/scannetpp/scannetpp). Before running it, replace the hard-coded dataset paths with yours and change `scenes[9:]` to `scenes`, otherwise the first nine scenes are skipped. It writes the labels to `semantics/`, in both `iphone/` and `dslr/`, in this format:
   - 16-bit single-channel PNG. The value is the index of the class in the official `semantic_classes.txt` (2878 classes, same order as [scannetpp_all.json](LISA/datasets/object_categories_files/scannetpp_all.json)) **plus 1**; 0 means unlabeled.
   - One third of the original resolution: 640x480 for the iPhone.
   - iPhone: one label every 10 video frames, named `frame_<number>.png` with six digits.
   - DSLR: one label per image, with the same name as the image and undistorted in the same way as `resized_undistorted_images`.
2. Pack the labels:

```bash
cd $LISA_DATA_ROOT/scannetpp/data
for scene in */; do
  for sensor in iphone dslr; do
    tar -cf $scene/$sensor/semantics.tar -C $scene/$sensor/semantics .
  done
done
```

### ACDC

Download and unzip `rgb_anon` and `gt` into `acdc/`, then pack every split. The `*_ref` splits are the clear-weather reference images, from which the `clear` domain is built.

```bash
cd $LISA_DATA_ROOT/acdc
for folder in rgb_anon gt; do
  for condition in fog night rain snow; do
    for split in train val train_ref val_ref; do
      tar -cf $folder/$condition/$split.tar -C $folder/$condition $split
    done
  done
done
```

### MUSES

Download and unzip `frame_camera` and `gt_semantic` into `muses/`, then pack every weather condition:

```bash
cd $LISA_DATA_ROOT/muses
for folder in frame_camera gt_semantic; do
  for split in train val; do
    for weather in clear fog rain snow; do
      tar -cf $folder/$split/$weather.tar -C $folder/$split/$weather day night
    done
  done
done
```

## 3. Adapter library

Run the scripts from the repository root. The training and descriptor scripts in this section skip domains that are already done, so you can restart an interrupted run.

1. **Train one LoRA adapter per domain.** There are 1626 in total: 707 ScanNet, 906 ScanNet++, 5 ACDC and 8 MUSES. Adapters are saved under `LISA/adapters/`.
   ```bash
   python -m scripts.train_adapters_scannet
   python -m scripts.train_adapters_scannetpp
   python -m scripts.train_adapters_acdc
   python -m scripts.train_adapters_muses
   ```
2. **Compute each adapter's CLIP descriptor,** used for retrieval. Descriptors are saved under `LISA/embeddings/`.
   ```bash
   python -m scripts.compute_embeddings_scannet
   python -m scripts.compute_embeddings_scannetpp
   python -m scripts.compute_embeddings_acdc
   python -m scripts.compute_embeddings_muses
   ```

## 4. Experiments

Each experiment runs 50 sequences, drawn with a fixed seed, so all methods see the same sequences. `--n_sequences N` runs only the first N. The multi-signal scripts default to the paper's hyperparameters: `--window 21 --tau2 2.0 --tau3 0.15 --j_nearest 10`.

| Paper | Sequences | Scripts (`python -m scripts.<name>`) |
|---|---|---|
| Table I | 16 domains: ScanNet, ACDC, ScanNet++, MUSES | `test_tf_ctta_zeroshot`, `test_tf_ctta_entropy`, `test_tf_ctta_dss`, `test_tf_ctta_periodic`, `test_tf_ctta_multisignal`, `test_tf_ctta_semla` (per-frame) |
| Table II, out of distribution | 4 domains: ScanNet++ DSLR, then ACDC. Adapters from ScanNet, ScanNet++ iPhone and MUSES only | `test_tf_ctta_ood_zeroshot`, `test_tf_ctta_ood_multisignal`, `test_tf_ctta_ood_semla` |
| Fig. 4, signal ablation | 8 domains: ScanNet, ACDC, ScanNet++, MUSES | `test_tf_ctta_ablation_multisignal` (all 7 signal combinations; `--signals visual drift semantic_drift` runs one), `test_tf_ctta_ablation_semla` (per-frame) |

Results are written to `LISA/results/sed_large/tf_ctta/`, one folder per method and sequence. Each sequence folder holds one `NNN_metrics_<dataset>.json` per domain, with that domain's mIoU, and an `info.json` that lists the adaptations triggered in every domain (N_A).

The robot sequence (Fig. 3) and the Jetson latency measurements (Table III) are not included in this repository.

## 5. Running on a Slurm cluster

Each script in `scripts/` has a runner in `scripts/cluster/` and a launcher, `scripts/cluster/jobs_<name>.py`. The launcher splits the work into Slurm jobs. For example:

```bash
python -m scripts.cluster.jobs_test_tf_ctta_multisignal --jobs 10 --dry_run   # print the sbatch scripts
python -m scripts.cluster.jobs_test_tf_ctta_multisignal --jobs 10             # submit them
```

Options common to all launchers are `--jobs`, `--gpus`, `--time`, `--repo_dir`, `--activate` (the command that activates the environment), `--mail_user` and `--dry_run`. The defaults are those of our cluster: set at least `--gpus` (the GPU request line) and `--activate` for yours. Logs go to `logs/<experiment>/`.

## License

This code is released under the [Apache License 2.0](LICENSE). The repository also includes code from [SED](https://github.com/xb534/SED) (`sed/`), [CAT-Seg](https://github.com/cvlab-kaist/CAT-Seg) (`cat_seg/`) and [OpenCLIP](https://github.com/mlfoundations/open_clip) (`open_clip/`), which remains under its original licenses.
