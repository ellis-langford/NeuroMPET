"""Run cortical segmentation and generate regional masks."""

import os
import sys
import shlex
import subprocess

import nibabel as nib
import numpy as np
import ants

from src.core.segmentation_masks import (BRAINSTEM_LABELS, align_labels, load_region_mask, merge_nextbrain,
                                         read_label_mapping, same_grid, save_labels, write_label_mapping)


class CorticalSeg(object):
    """Generate atlas segmentations and required regional masks."""

    def __init__(self, plugin_obj):
        """Initialise segmentation state and copy required pipeline attributes."""
        self._label_cache = {}
        self.label_mapping = None
        self.nextbrain_ids = None
        # Check all expected attributes are present
        to_inherit = ["loggers",
                     "parameters",
                     "input_dir",
                     "interim_dir",
                     "output_dir",
                     "segmentation_dir",
                     "log_dir",
                     "regions",
                     "region_definitions",
                     "synthseg_env"]
        for attr in to_inherit:
            try:
                setattr(self, attr, getattr(plugin_obj, attr))
            except AttributeError as e:
                print(f"Attribute Error - {e}")
                sys.exit(1)

    def resolve_segmentation_regions(self):
        """
        Resolve the segmentation masks required for the requested regions.

        Returns:
        ---
        tuple[list, bool]: Regions to binarise and whether lateralised brainstem masks are required.
        """
        segmentation_regions = []
        split_brainstem = False

        for region_name in self.regions:
            # Get region definition
            region_definition = self.region_definitions[region_name]

            # If region is a segmentation, add to list of regions to binarise
            if region_definition["region_type"] == "segmentation":
                if region_name not in segmentation_regions:
                    segmentation_regions.append(region_name)
                continue

            # If region is brainstem_L or brainstem_R, set flag to split brainstem
            if region_name in ("brainstem_L", "brainstem_R"):
                split_brainstem = True
                if "brainstem" not in segmentation_regions:
                    segmentation_regions.append("brainstem")
                continue

            # If region makes up a derived region, add source regions to list of regions to binarise
            for source_region in region_definition.get("combine_regions",
                                                       []) + region_definition.get("subtract_regions",
                                                       []):
                source_definition = self.region_definitions.get(source_region)
                if source_definition is None:
                    self.loggers.errors(f"Unknown source region {source_region} for derived region {region_name}")
                if source_definition["region_type"] != "segmentation":
                    self.loggers.errors(f"Derived region {region_name} depends on "
                                        f"non-segmentation source region {source_region}")
                if source_region not in segmentation_regions:
                    segmentation_regions.append(source_region)

        return segmentation_regions, split_brainstem

    def run_command(self, arguments):
        """
        Run a FreeSurfer command with the existing environment and shared log.

        Parameters:
        ---
        arguments (list[str]): Command name and arguments passed to FreeSurfer.
        """
        command = 'source "$FREESURFER_HOME/SetUpFreeSurfer.sh" && ' + shlex.join(arguments)
        self.loggers.verbose_log(f"Segmentation command: {command}")
        log_path = os.path.join(self.log_dir, "segmentation.log")
        with open(log_path, "a") as outfile:
            result = subprocess.run(["bash", "-c", command], stdout=outfile,
                                    stderr=subprocess.STDOUT, env=self.synthseg_env)
        if result.returncode != 0:
            self.loggers.errors(f"{arguments[0]} failed; see {log_path}")

    def load_atlas_output(self, source):
        """
        Load integer atlas labels aligned to the input MRI grid.

        Parameters:
        ---
        source (str): Atlas output image path.

        Returns:
        ---
        tuple: Integer label data and reference image.
        """
        if not os.path.isfile(source):
            self.loggers.errors(f"Segmentation output not found: {source}")
        reference = nib.load(self.input_im)
        image = align_labels(nib.load(source), reference)
        data = np.asanyarray(image.dataobj)
        if not np.all(np.isfinite(data)) or not np.all(data == np.rint(data)) or data.min() < 0:
            self.loggers.errors(f"Non-integer or invalid atlas labels in {source}")
        # Preserve all original label IDs, including any larger atlas IDs.
        dtype = np.min_scalar_type(int(data.max()))
        return data.astype(dtype, copy=False), reference

    def run_synthseg(self):
        """Run SynthSeg and retain only its aligned multi-label segmentation."""
        output = os.path.join(self.interim_dir, "synthseg.nii.gz")
        command = ["mri_synthseg", "--i", self.input_im, "--o", output]
        if not self.parameters["use_gpu"]:
            command.append("--cpu")
        self.run_command(command)
        data, reference = self.load_atlas_output(output)
        save_labels(data, reference, os.path.join(self.segmentation_dir, "synthseg.nii.gz"), dtype=data.dtype)

    def run_nextbrain(self):
        """Run the bundled NextBrain CLI for both hemispheres."""
        # The newer CLI uses an explicit side, device and output resolution.
        # For 1 mm MRI this requests a 1 mm segmentation directly.
        resolution = str(float(min(nib.load(self.input_im).header.get_zooms()[:3])))
        device = "cuda" if self.parameters["use_gpu"] else "cpu"
        outdir = os.path.join(self.interim_dir, "nextbrain")
        os.makedirs(outdir, exist_ok=True)
        hemispheres = {}
        for side in ("left", "right"):
            # Reuse the same work directory for shared NextBrain/SuperSynth files.
            command = ["mri_histo_atlas_segment_fireants", "--i", self.input_im,
                       "--o", outdir, "--side", side, "--mode", "invivo",
                       "--device", device, "--resolution", resolution]
            self.run_command(command)
            hemispheres[side], reference = self.load_atlas_output(os.path.join(outdir, f"seg.{side}.nii.gz"))

        # Consolidate both aligned images into one lossless multi-label image.
        merged, self.nextbrain_ids = merge_nextbrain(hemispheres["left"], hemispheres["right"])
        save_labels(merged, reference, os.path.join(self.segmentation_dir, "nextbrain.nii.gz"), dtype=merged.dtype)

    def get_mask(self, region):
        """
        Extract a region and fail early if its configured labels are absent.

        Parameters:
        ---
        region (str): Region name to extract.

        Returns:
        ---
        tuple: Boolean region mask and reference NIfTI image.
        """
        try:
            mask, reference = load_region_mask(region,
                                               self.segmentation_dir,
                                               self.region_definitions,
                                               self._label_cache,
                                               self.label_mapping)
        except (FileNotFoundError, ValueError, KeyError) as error:
            self.loggers.errors(str(error))
        if not np.any(mask):
            self.loggers.errors(f"Empty segmentation for {region}; check atlas labels and segmentation log")
        return mask, reference

    def register_mni_atlas(self):
        """
        Register MNI-ICBM152 CerebrA atlas labels to subject space.

        Reference:
            Manera AL, Dadar M, Fonov V, Collins DL. (2020)
            CerebrA, registration and manual label correction of Mindboggle-101 atlas
            for MNI-ICBM152 template. Scientific Data, 7, 237
            https://doi.org/10.1038/s41597-020-00564-0
        """
        # Define paths
        atlas_t1 = "/app/assets/mni_icbm152_atlas_t1.nii.gz"
        atlas_labels = "/app/assets/mni_icbm152_CerebrA_atlas_labels.nii.gz"
        atlas_labels_out = os.path.join(self.interim_dir, "mni_icbm152_labels_subjectspace.nii.gz")
        brainstem_seg = os.path.join(self.interim_dir, "brainstem_bin.nii.gz")
        brainstem, reference = self.get_mask("brainstem")
        save_labels(brainstem, reference, brainstem_seg)

        # Register atlas T1 to subject space
        registration = ants.registration(fixed=ants.image_read(self.input_im),
                                         moving=ants.image_read(atlas_t1),
                                         type_of_transform="Affine",
                                         outprefix=os.path.join(self.interim_dir, "atlas_registration_"))

        # Apply the transform to atlas labels
        transformed_labels = ants.apply_transforms(fixed=ants.image_read(self.input_im),
                                                   moving=ants.image_read(atlas_labels),
                                                   transformlist=[registration["fwdtransforms"][0]],
                                                   interpolator="nearestNeighbor")

        # Resample to match brainstem segmentation space
        resampled = ants.resample_image_to_target(image=transformed_labels,
                                                  target=ants.image_read(brainstem_seg),
                                                  interp_type="nearestNeighbor")

        # Save the transformed and resampled atlas labels
        ants.image_write(resampled, atlas_labels_out)
        self.atlas_in_subj = atlas_labels_out

        # Check output
        if not os.path.exists(atlas_labels_out):
            self.loggers.errors("Transformation of atlas labels to subject space failed")

    def split_brainstem(self):
        """
        Split the binarised brainstem into left and right masks.
        """
        # Load brainstem segmentation
        brainstem_seg = nib.load(os.path.join(self.interim_dir, "brainstem_bin.nii.gz"))
        brainstem_data = brainstem_seg.get_fdata().astype(np.uint8)
        affine = brainstem_seg.affine

        # Load atlas labels
        atlas_img = nib.load(self.atlas_in_subj)
        atlas_data = atlas_img.get_fdata().astype(int)

        # Create left and right masks
        mask = brainstem_data > 0
        left_mask = np.zeros_like(brainstem_data, dtype=np.uint8)
        right_mask = np.zeros_like(brainstem_data, dtype=np.uint8)
        left_vox = np.isin(atlas_data, [62]) & mask
        right_vox = np.isin(atlas_data, [11]) & mask
        left_mask[left_vox] = 1
        right_mask[right_vox] = 1

        # Identify remaining unassigned voxels
        assigned = left_vox | right_vox
        leftovers = mask & (~assigned)

        # Assign based on RAS coordinates
        if np.any(leftovers):
            coords = np.array(np.nonzero(leftovers)).T
            ras_coords = nib.affines.apply_affine(affine, coords)

            for (i, j, k), ras in zip(coords, ras_coords):
                if ras[0] < 0:
                    left_mask[i, j, k] = 1
                else:
                    right_mask[i, j, k] = 1

        # Embed the existing lateralisation into SynthSeg without changing other labels.
        synthseg_path = os.path.join(self.segmentation_dir, "synthseg.nii.gz")
        synthseg = nib.load(synthseg_path)
        original = np.asanyarray(synthseg.dataobj)
        if not same_grid(synthseg, brainstem_seg) or not np.array_equal(original == 16, mask):
            self.loggers.errors("Brainstem mask does not match SynthSeg label 16")
        if np.any(np.isin(original, list(BRAINSTEM_LABELS.values()))):
            self.loggers.errors("Brainstem labels collide with existing SynthSeg labels")

        # Use an integer type large enough for the new IDs and preserve the original grid.
        dtype = np.min_scalar_type(max(int(original.max()), max(BRAINSTEM_LABELS.values())))
        data = original.astype(dtype, copy=True)
        data[left_mask > 0] = BRAINSTEM_LABELS["brainstem_L"]
        data[right_mask > 0] = BRAINSTEM_LABELS["brainstem_R"]
        save_labels(data, synthseg, synthseg_path, dtype=dtype)
        self._label_cache.clear()

    def create_global_mask(self):
        """Save the ventricular and global brain masks required downstream."""
        wholebrain, reference = self.get_mask("wholebrain")
        ventricles, _ = self.get_mask("ventricles")
        save_labels(ventricles, reference, os.path.join(self.segmentation_dir, "ventricles.nii.gz"))
        save_labels(wholebrain & ~ventricles, reference, os.path.join(self.segmentation_dir, "global.nii.gz"))

    def run_cortical_seg(self):
        """
        Run cortical segmentation and generate required binary region masks.
        """
        self.loggers.plugin_log("Running cortical segmentation")
        os.makedirs(self.segmentation_dir, exist_ok=True)

        # Set up paths and parameters for atlas segmentations
        segmentation_regions, split_brainstem = self.resolve_segmentation_regions()
        for required_region in ["wholebrain", "ventricles"]:
            if required_region not in segmentation_regions:
                segmentation_regions.append(required_region)

        synthseg_regions = []
        nextbrain_regions = []
        for region in segmentation_regions:
            region_definition = self.region_definitions.get(region, {})
            has_synthseg_labels = bool(region_definition.get("synthseg_labels"))
            has_nextbrain_labels = bool(region_definition.get("nextbrain_labels"))

            if has_synthseg_labels:
                synthseg_regions.append(region)
            elif has_nextbrain_labels:
                nextbrain_regions.append(region)
            else:
                self.loggers.errors(f"Segmentation region {region} must define "
                                    f"synthseg_labels or nextbrain_labels")

        # Determine input image for atlas segmentation based on which steps have been run
        if self.parameters["run_registration"] or self.parameters["run_preprocessing"]:
            self.input_im = os.path.join(self.output_dir, "image.nii.gz")
        else:
            self.input_im = os.path.join(self.input_dir, "image.nii.gz")
        self.loggers.verbose_log(f"Segmentation input image: {self.input_im}")

        # Use a stable interim directory; pipeline cleanup controls retention.
        self.interim_dir = os.path.join(self.interim_dir, "segmentations")
        os.makedirs(self.interim_dir, exist_ok=True)
        if synthseg_regions:
            self.run_synthseg()
        if nextbrain_regions:
            self.run_nextbrain()

        # Preserve the existing CerebrA-based brainstem lateralisation.
        if split_brainstem:
            self.register_mni_atlas()
            self.split_brainstem()

        # The mapping is needed for extraction even when atlas retention is disabled.
        write_label_mapping(self.segmentation_dir, self.region_definitions, split_brainstem, self.nextbrain_ids)
        self.label_mapping = read_label_mapping(self.segmentation_dir)
        self.create_global_mask()

        # Optionally write individual masks for compatibility or manual editing.
        # If multi-label images are disabled, keep the full set of requested masks.
        retain_labels = self.parameters.get("retain_multilabel_segmentations", True)
        save_masks = self.parameters.get("save_region_masks", False) or not retain_labels
        if split_brainstem:
            segmentation_regions.extend(["brainstem_L", "brainstem_R"])
        for region in dict.fromkeys(segmentation_regions):
            if region == "ventricles":
                continue
            mask, reference = self.get_mask(region)
            if save_masks:
                save_labels(mask, reference, os.path.join(self.segmentation_dir, f"{region}_bin.nii.gz"))

        if not retain_labels:
            for filename in ("synthseg.nii.gz", "nextbrain.nii.gz", "segmentation_labels.json"):
                path = os.path.join(self.segmentation_dir, filename)
                if os.path.isfile(path):
                    os.remove(path)

        self._label_cache.clear()
