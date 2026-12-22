"""Load regional masks from labelled images or previously saved binary masks."""

import os
import json

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to

BRAINSTEM_LABELS = {"brainstem_L": 16001, "brainstem_R": 16002}


def same_grid(first, second):
    """
    Check whether two images have matching shapes and spatial transforms.

    Parameters:
    ---
    first (nib.spatialimages.SpatialImage): First image to compare.
    second (nib.spatialimages.SpatialImage): Second image to compare.

    Returns:
    ---
    bool: Whether image shapes and spatial transforms match within tolerance.
    """
    return first.shape == second.shape and np.allclose(first.affine, second.affine, rtol=0, atol=1e-5)


def align_labels(image, reference):
    """
    Align discrete labels to the input MRI only when the grids differ.

    Parameters:
    ---
    image (nib.spatialimages.SpatialImage): Label image to align.
    reference (nib.spatialimages.SpatialImage): Image defining the target voxel grid.

    Returns:
    ---
    nib.spatialimages.SpatialImage: Label image on the reference grid.
    """
    if len(image.shape) != 3 or len(reference.shape) != 3:
        raise ValueError("Segmentation and reference must be 3D images")
    if not same_grid(image, reference):
        image = resample_from_to(image, reference, order=0)
    return image


def save_labels(data, reference, path, dtype=np.uint8):
    """
    Save integer-valued labels with the reference image's spatial geometry.

    Parameters:
    ---
    data (np.ndarray): Label values to save.
    reference (nib.spatialimages.SpatialImage): Image supplying spatial geometry and header.
    path (str): Destination image path.
    dtype (numpy dtype): Storage data type for label values.
    """
    header = reference.header.copy()
    header.set_data_dtype(dtype)
    header.set_slope_inter(1, 0)
    image = nib.Nifti1Image(np.asarray(data, dtype=dtype), reference.affine, header)
    nib.save(image, path)


def default_region_sources(region, definitions):
    """
    Resolve the original atlas sources for a direct anatomical region.

    Parameters:
    ---
    region (str): Region name.
    definitions (dict): Pipeline region definitions.

    Returns:
    ---
    list: Source filenames and label IDs.
    """
    definition = definitions[region]
    if region in ("brainstem_L", "brainstem_R"):
        return [("brainstem_sides.nii.gz", [1 if region.endswith("_L") else 2])]
    if definition.get("synthseg_labels"):
        return [("synthseg.nii.gz", definition["synthseg_labels"])]
    if definition.get("nextbrain_labels"):
        sides = {"L": ["left"], "R": ["right"]}.get(definition.get("side"), ["left", "right"])
        return [(f"nextbrain.{side}.nii.gz", definition["nextbrain_labels"]) for side in sides]
    return []


def merge_nextbrain(left, right):
    """
    Combine hemisphere labels without losing voxels where the images overlap.

    Parameters:
    ---
    left (np.ndarray): Left hemisphere integer label image.
    right (np.ndarray): Right hemisphere integer label image on the same grid.

    Returns:
    ---
    tuple: Merged 3D label image and original-to-merged label IDs for each side.
    """
    if left.shape != right.shape or left.ndim != 3:
        raise ValueError("NextBrain hemispheres must share a 3D voxel grid")

    # Keep left IDs and reserve a separate range for right IDs.
    offset = max(10000, int(max(left.max(), right.max())) + 1)
    overlap = (left > 0) & (right > 0)
    first_overlap = offset + int(right.max()) + 1
    dtype = np.min_scalar_type(first_overlap + int(np.count_nonzero(overlap)))
    merged = left.astype(dtype, copy=True)
    right_only = (right > 0) & ~overlap
    merged[right_only] = right[right_only].astype(dtype) + offset

    # Record the original label IDs in each hemisphere, including unshared voxels.
    label_ids = {"left": {int(label): [int(label)] for label in np.unique(left) if label > 0},
                 "right": {int(label): [int(label) + offset] for label in np.unique(right) if label > 0}}

    # Assign a separate ID to each overlapping label pair so both original masks remain recoverable.
    if np.any(overlap):
        pairs, inverse = np.unique(np.column_stack((left[overlap], right[overlap])), axis=0, return_inverse=True)
        merged[overlap] = first_overlap + inverse.reshape(-1)
        for idx, (left_id, right_id) in enumerate(pairs):
            label_ids["left"][int(left_id)].append(first_overlap + idx)
            label_ids["right"][int(right_id)].append(first_overlap + idx)
    return merged, label_ids


def write_label_mapping(segmentation_dir, definitions, split_brainstem=False, nextbrain_ids=None):
    """
    Save the atlas label IDs for regions available in retained multi-label images.

    Parameters:
    ---
    segmentation_dir (str): Directory containing atlas images.
    definitions (dict): Pipeline region definitions.
    split_brainstem (bool): Whether SynthSeg brainstem label 16 was lateralised.
    nextbrain_ids (dict): Original-to-merged NextBrain label IDs by hemisphere, if available.
    """
    regions = {}
    for region, definition in definitions.items():
        sources = default_region_sources(region, definitions)

        # Replace the original brainstem label in every SynthSeg-derived region.
        if split_brainstem and region in BRAINSTEM_LABELS:
            sources = [("synthseg.nii.gz", [BRAINSTEM_LABELS[region]])]
        elif split_brainstem and 16 in definition.get("synthseg_labels", []):
            labels = [label for label in definition["synthseg_labels"] if label != 16]
            sources = [("synthseg.nii.gz", labels + list(BRAINSTEM_LABELS.values()))]

        # Resolve hemisphere-specific and bilateral regions using the merged label IDs.
        if nextbrain_ids is not None and definition.get("nextbrain_labels"):
            sides = {"L": ["left"], "R": ["right"]}.get(definition.get("side"), ["left", "right"])
            labels = sorted({label for side in sides for original in definition["nextbrain_labels"]
                             for label in nextbrain_ids[side].get(original, [])})
            sources = [("nextbrain.nii.gz", labels)] if labels else []
        if sources and all(os.path.isfile(os.path.join(segmentation_dir, name)) for name, _ in sources):
            # Generated atlases use one image per source, with IDs matching its voxel values.
            filename, labels = sources[0]
            if len(sources) != 1 or filename not in ("synthseg.nii.gz", "nextbrain.nii.gz"):
                raise ValueError(f"Expected a single consolidated atlas for {region}")
            regions[region] = {"source": filename.split(".")[0], "labels": labels}

    # Keep one readable entry per region, without internal remapping tables or LUT text.
    with open(os.path.join(segmentation_dir, "segmentation_labels.json"), "w") as f:
        entries = [f"    {json.dumps(region)}: {json.dumps(entry)}" for region, entry in regions.items()]
        f.write("{\n" + ",\n".join(entries) + "\n}\n")


def read_label_mapping(segmentation_dir):
    """
    Read an optional region-to-image label mapping for external segmentations.

    Parameters:
    ---
    segmentation_dir (str): Directory containing the label JSON.

    Returns:
    ---
    dict or None: Region sources, or None for the original atlas defaults.
    """
    path = os.path.join(segmentation_dir, "segmentation_labels.json")
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        mapping = json.load(f)
    regions = mapping.get("regions", mapping) if isinstance(mapping, dict) else None
    if not isinstance(regions, dict):
        raise ValueError(f"Expected a region dictionary in {path}")

    # Validate all declared filenames and label lists before extracting masks.
    sources = {}
    for region, entries in regions.items():
        if isinstance(entries, dict):
            entries = [entries]
        if not isinstance(entries, list) or not entries:
            raise ValueError(f"No label sources defined for {region}")
        sources[region] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"Invalid label source for {region}")
            # Accept the new source name as well as legacy/external image filenames.
            filename, labels = entry.get("file"), entry.get("labels")
            if "source" in entry:
                source = entry["source"]
                if source not in ("synthseg", "nextbrain"):
                    raise ValueError(f"Unknown atlas source for {region}: {source}")
                filename = source + ".nii.gz"
            if not isinstance(filename,
                              str) or filename != os.path.basename(filename) or not filename.endswith((".nii", ".nii.gz")):
                raise ValueError(f"Expected an image filename (without directories) for {region}")
            if not isinstance(labels,
                              list) or not labels or not all(type(label) is int and label > 0 for label in labels):
                raise ValueError(f"Expected a list of positive integer labels for {region}")
            sources[region].append((filename, labels))
    return sources


def load_region_mask(region, segmentation_dir, definitions, cache=None, label_mapping=None):
    """
    Return a binary region mask without writing it to disk.

    Parameters:
    ---
    region (str): Region name.
    segmentation_dir (str): Directory of segmentation images.
    definitions (dict): Pipeline region definitions.
    cache (dict): Optional loaded label image cache.
    label_mapping (dict): Optional external atlas label mapping.

    Returns:
    ---
    tuple: Boolean mask and reference NIfTI image.
    """
    # Explicit binary masks take precedence, especially edited ventricles.
    stems = (region, f"{region}_bin") if region == "ventricles" else (f"{region}_bin", region)
    for stem in stems:
        for extension in (".nii.gz", ".nii"):
            path = os.path.join(segmentation_dir, stem + extension)
            if os.path.isfile(path):
                # A region-named atlas can be explicitly mapped instead of treated as binary.
                if stem == region and label_mapping and any(name == stem + extension for name,
                                                            _ in label_mapping.get(region, [])):
                    continue
                image = nib.load(path)
                data = np.asanyarray(image.dataobj)
                # Binary exports may use 1 or another single positive foreground value.
                if (data.ndim == 3
                    and np.all(np.isfinite(data))
                    and data.min() >= 0
                    and np.all((data == 0) | (data == data.max()))):
                    return data > 0, image
                raise ValueError(f"Expected a 3D binary mask in {path}; use the label JSON for multi-label images")

    # A supplied manifest is authoritative; the combined atlas requires its mapping.
    if label_mapping is None and definitions.get(region,
                                                 {}).get("nextbrain_labels") and os.path.isfile(os.path.join(segmentation_dir, "nextbrain.nii.gz")):
        raise ValueError(f"Combined NextBrain labels require the original segmentation_labels.json in "
                         f"{segmentation_dir}; supply the segmentation folder or --segmentation_labels")
    sources = label_mapping.get(region,
                                []) if label_mapping is not None else default_region_sources(region,
                                definitions)
    # The fixed lateralised SynthSeg IDs can be resolved safely without a JSON.
    if label_mapping is None:
        if region in BRAINSTEM_LABELS and not os.path.isfile(os.path.join(segmentation_dir,
                                                                          "brainstem_sides.nii.gz")):
            sources = [("synthseg.nii.gz", [BRAINSTEM_LABELS[region]])]
        elif definitions.get(region, {}).get("synthseg_labels") and 16 in definitions[region]["synthseg_labels"]:
            sources = [("synthseg.nii.gz",
                        definitions[region]["synthseg_labels"] + list(BRAINSTEM_LABELS.values()))]
    if not sources:
        raise ValueError(f"No direct segmentation source defined for {region}")

    mask, reference = None, None
    for filename, labels in sources:
        path = os.path.join(segmentation_dir, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing segmentation for {region}: {path}")
        if cache is not None and path in cache:
            data, image = cache[path]
        else:
            image = nib.load(path)
            data = np.asanyarray(image.dataobj)
            if data.ndim != 3:
                raise ValueError(f"Expected a 3D segmentation in {path}")
            if cache is not None:
                cache[path] = (data, image)
        if reference is not None and not same_grid(reference, image):
            raise ValueError(f"Segmentation grids differ for {region}")
        selected = np.isin(data, labels)
        if mask is None:
            mask, reference = selected, image
        else:
            mask |= selected
    return mask, reference
