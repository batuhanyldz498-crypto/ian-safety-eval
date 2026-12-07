"""Optional Colab inference. Importing this module does not import torch or load weights."""

import hashlib
import itertools
import shutil
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np

NNUNET_VERSION = "2.6.2"
RELEASE_MD5 = "b71cd5230168d28a4f71b078265b76be"
MODEL = "Dataset112_DentalSegmentator_v100/nnUNetTrainer__nnUNetPlans__3d_fullres/"


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(2**20), b""):
            h.update(part)
    return h.hexdigest()


def unpack_release(archive, target):
    """Use only the exact owner-supplied Zenodo release. No fetching or extractall."""
    if digest(archive, "md5") != RELEASE_MD5:
        raise ValueError("Expected the unmodified Zenodo 10829675 v100 archive")
    with zipfile.ZipFile(archive) as z:
        for name in ("plans.json", "dataset.json", "fold_0/checkpoint_final.pth"):
            dst = target / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            with z.open(MODEL + name) as src, dst.open("xb") as out:
                shutil.copyfileobj(src, out)


def mirror_views(axes):
    axes = tuple(axes) if axes is not None else ()
    if not axes or not set(axes) <= {0, 1, 2} or len(set(axes)) != len(axes):
        raise ValueError("No valid checkpoint-authorized 3D mirror axes. Stop the TTA study.")
    return [c for k in range(len(axes) + 1) for c in itertools.combinations(axes, k)]


def view_logits(network, x, axes, flip):
    """Map a single tile prediction back before native Gaussian stitching."""
    if not axes:
        return network(x)
    dims = tuple(int(i) + 2 for i in axes)  # batch, channel, three spatial axes
    return flip(network(flip(x, dims)), dims)


def initialize(folder):
    if version("nnunetv2") != NNUNET_VERSION:
        raise ValueError(f"Use nnunetv2=={NNUNET_VERSION}. The tile hook is version-specific.")
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    if not torch.cuda.is_available():
        raise RuntimeError("Select an owner-operated Colab GPU runtime")

    class ViewPredictor(nnUNetPredictor):
        selected_view = None

        def _internal_maybe_mirror_and_predict(self, x):
            if self.selected_view is None:
                return super()._internal_maybe_mirror_and_predict(x)
            return view_logits(self.network, x, self.selected_view, torch.flip)

    p = ViewPredictor(
        tile_step_size=0.5,
        use_gaussian=True,
        use_mirroring=True,
        perform_everything_on_device=True,
        device=torch.device("cuda", 0),
        allow_tqdm=False,
    )
    p.initialize_from_trained_model_folder(str(folder), use_folds=(0,))
    if len(p.list_of_parameters) != 1 or p.label_manager.num_segmentation_heads != 6:
        raise ValueError("Unexpected DentalSegmentator output configuration")
    mirror_views(p.allowed_mirroring_axes)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return p


def infer(p, image, scratch):
    """Run stock TTA and separate individual views. Never average hard labels."""
    import torch
    from nnunetv2.inference.export_prediction import (
        convert_predicted_logits_to_segmentation_with_correct_shape,
    )

    pm, cfg = p.plans_manager, p.configuration_manager
    data, _, props = cfg.preprocessor_class(verbose=False).run_case(
        [str(image)], None, pm, cfg, p.dataset_json
    )
    x = torch.from_numpy(np.ascontiguousarray(data))
    rw = pm.image_reader_writer_class()
    paths = []
    try:
        for k, axes in enumerate([None, *mirror_views(p.allowed_mirroring_axes)]):
            p.selected_view = axes
            logits = p.predict_logits_from_preprocessed_data(x)
            if not torch.isfinite(logits).all():
                raise ValueError("Nonfinite inference logits")
            seg = convert_predicted_logits_to_segmentation_with_correct_shape(
                logits, pm, cfg, p.label_manager, props
            )
            dst = scratch / f"result_{k}.nii.gz"
            rw.write_seg(seg, str(dst), props)
            paths.append(dst)
            del logits, seg
    finally:
        p.selected_view = None
    return paths[0], paths[1:]  # views[0] is a fresh identity / no-TTA replay
