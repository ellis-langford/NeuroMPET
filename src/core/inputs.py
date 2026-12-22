"""Validate pipeline inputs and stage files for enabled processing steps."""

import os
import sys
import shutil
import glob
import tempfile

import nibabel as nib
import numpy as np


class Inputs(object):
    """Resolve inputs and manage files for the selected pipeline stages."""

    def __init__(self, plugin_obj):
        """Copy the pipeline attributes required for input preparation."""
        # Check all expected attributes are present
        to_inherit = ["loggers",
                     "parameters",
                     "base_dir",
                     "log_dir",
                     "input_dir",
                     "interim_dir",
                     "output_dir",
                     "synthseg_env",
                     "region_definitions"]

        # Inherit required attributes from pipeline object
        for attr in to_inherit:
            try:
                setattr(self, attr, getattr(plugin_obj, attr))
            except AttributeError as e:
                print(f"Attribute Error - {e}")
                sys.exit(1)

    def resolve_files(self, input_flag: str, extensions: tuple, required: bool = True):
        """
        Resolve one path, a directory, or a list of files.

        Parameters:
        ---
        input_flag (str): Configuration flag.
        extensions (tuple): Allowed filename extensions.
        required (bool): Whether the flag must be supplied.

        Returns:
        ---
        list: Validated absolute file paths.
        """
        value = self.parameters.get(input_flag)
        if not value:
            if required:
                self.loggers.errors(f"Required input --{input_flag} has not been provided")
            return []

        # Directories can contain ancillary files; select only supported inputs.
        if isinstance(value, str) and os.path.isdir(value):
            files = sorted(path for path in glob.glob(os.path.join(value, "**", "*"), recursive=True)
                           if os.path.isfile(path) and path.lower().endswith(extensions))
        else:
            files = value if isinstance(value, list) else value.split(",")
            files = [path.strip() for path in files if path.strip()]

        # Explicit lists must contain valid files with the correct extensions.
        for path in files:
            if not os.path.isfile(path) or not path.lower().endswith(extensions):
                self.loggers.errors(f"Invalid --{input_flag} file: {path}; expected {extensions}")
        if not files:
            self.loggers.errors(f"No matching files found for --{input_flag}")
        return list(dict.fromkeys(os.path.abspath(path) for path in files))

    def copy_input(self, source: str, target: str):
        """
        Stage a file, allowing an already staged file to be reused.

        Parameters:
        ---
        source (str): Source path.
        target (str): Staged path.
        """
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if os.path.exists(target) and os.path.samefile(source, target):
            return
        shutil.copy2(source, target)

    def stage_single(self, flag: str, target: str, extensions: tuple, default=None):
        """
        Stage one required file under a consistent name.

        Parameters:
        ---
        flag (str): Configuration flag.
        target (str): Staged path.
        extensions (tuple): Allowed file extensions.
        default (str): Optional default input.
        """
        files = self.resolve_files(flag, extensions, required=default is None) or [default]
        if len(files) > 1 and flag in ("solver_labels_file", "labels_file"):
            files = [path for path in files if os.path.basename(path) == os.path.basename(target)]
        if len(files) != 1 or not os.path.isfile(files[0]):
            self.loggers.errors(f"Expected one valid file for --{flag}: {files}")
        self.copy_input(files[0], target)

    def stage_group(self, files: list, target: str):
        """
        Stage a fresh collection without deleting source files before copying.

        Parameters:
        ---
        files (list): Source paths.
        target (str): Destination directory.
        """
        names = [os.path.basename(path) for path in files]
        if len(names) != len(set(names)):
            self.loggers.errors(f"Duplicate filenames in inputs for {target}: {names}")

        # Stage before replacing the directory, including when it is the source.
        with tempfile.TemporaryDirectory(dir=self.input_dir) as staging:
            for source, name in zip(files, names):
                shutil.copy2(source, os.path.join(staging, name))
            if os.path.isdir(target):
                shutil.rmtree(target)
            os.replace(staging, target)

    def define_paths(self):
        """
        Define all working paths used by the pipeline input layer.
        """
        # Input image & atlas
        self.input_im = os.path.join(self.input_dir, "image.nii.gz")
        self.atlas = os.path.join(self.input_dir, "atlas.nii.gz")

        # Segmentations
        self.segmentation_dir = (os.path.join(self.output_dir, "segmentations")
                                 if self.parameters["run_cortical_segmentation"]
                                 else os.path.join(self.input_dir, "segmentations"))
        self.global_mask_file = os.path.join(self.segmentation_dir, "global.nii.gz")

        # Surfaces
        self.surface_dir = (os.path.join(self.output_dir, "surfaces")
                            if self.parameters["run_surface_generation"]
                            else os.path.join(self.input_dir, "surfaces"))
        self.global_surface_file = os.path.join(self.surface_dir, "global.stl")

        # Meshes
        self.mesh_dir = (os.path.join(self.output_dir, "meshes")
                         if self.parameters["run_mesh_generation"]
                         else os.path.join(self.input_dir, "meshes"))
        self.mesh_file = os.path.join(self.mesh_dir, "global.vtk")
        self.mesh_volume_file = None

        # Modelling
        self.modelling_dir = (os.path.join(self.output_dir, "modelling")
                              if self.parameters["run_modelling"]
                              else os.path.join(self.input_dir, "modelling"))

        # Mesh mapping
        self.labels_dir = (os.path.join(self.output_dir, "labels")
                           if self.parameters["run_mesh_mapping"]
                           else os.path.join(self.input_dir, "labels"))
        self.labels_file = (os.path.join(self.labels_dir, "labels.txt"))
        self.solver_labels_file = (os.path.join(self.labels_dir, "solver_labels.txt"))

        # Boundary conditions
        bc_name = ("boundary_conditions_scaled.csv"
                   if self.parameters.get("bc_is_scaled") else "boundary_conditions_per_ml.csv")
        self.bc_file = os.path.join(self.input_dir, bc_name)

    def validate_pipeline_steps(self):
        """
        Ensure enabled stages are consecutive with no disabled stage in the middle.
        """
        # Ordered stage flags used to enforce consecutive execution
        stage_flags = [("run_preprocessing", self.parameters["run_preprocessing"]),
                       ("run_registration", self.parameters["run_registration"]),
                       ("run_cortical_segmentation", self.parameters["run_cortical_segmentation"]),
                       ("run_surface_generation", self.parameters["run_surface_generation"]),
                       ("run_mesh_generation", self.parameters["run_mesh_generation"]),
                       ("run_mesh_mapping", self.parameters["run_mesh_mapping"]),
                       ("run_modelling", self.parameters["run_modelling"]),
                       ("run_results_processing", self.parameters["run_results_processing"])]

        # Identify active stage span
        true_idx = [i for i, (_, enabled) in enumerate(stage_flags) if enabled]
        if not true_idx:
            self.loggers.errors("At least one pipeline stage must be enabled")

        # Detect disabled stages inside active span
        first, last = true_idx[0], true_idx[-1]
        for idx in range(first, last + 1):
            if not stage_flags[idx][1]:
                prev_enabled = stage_flags[idx - 1][0]
                missing_stage = stage_flags[idx][0]
                next_enabled = stage_flags[idx + 1][0]
                self.loggers.errors(f"Pipeline stages must be consecutive. "
                                    f"Found disabled middle stage --{missing_stage} between "
                                    f"--{prev_enabled} and --{next_enabled}")

    def resolve_regions(self):
        """
        Create region name list based on supplied user inputs or region names.
        """
        # Get regions from parameters
        configured_regions = self.parameters.get("regions", [])

        # Build lookup dictionaries for region resolution
        label_to_region = {definition["region_label"]: region_name
                           for region_name, definition in self.region_definitions.items()
                           if "region_label" in definition}
        user_input_to_regions = {}
        for region_name, definition in self.region_definitions.items():
            user_input = definition.get("user_input")
            if user_input is not None:
                user_input_to_regions.setdefault(int(user_input), []).append(region_name)

        base_name_to_regions = {}
        for region_name in self.region_definitions:
            if region_name.endswith("_L") or region_name.endswith("_R"):
                base_name = region_name[:-2]
                base_name_to_regions.setdefault(base_name, []).append(region_name)

        def sort_regions(region_names):
            """
            Sort regions with left-sided entries first, then right-sided entries, then others.

            Parameters:
            ---
            region_names (list[str]): Region names to order.

            Returns:
            ---
            list[str]: Names ordered by left side, right side, then other entries.
            """
            return sorted(region_names,
                          key=lambda name: {"L": 0, "R": 1}.get(self.region_definitions[name].get("side"), 2))

        single_region_names = {region_name
                               for region_name in self.region_definitions
                               if region_name not in base_name_to_regions}

        # Support comma-separated region lists as well as lists of strings/ints
        if isinstance(configured_regions, str):
            configured_regions = [region.strip() for region in configured_regions.split(",") if region.strip()]

        # Resolve user inputs to internal region names and validate all entries
        self.region_labels = []
        self.regions = []
        for region in configured_regions:
            resolved_regions = []
            region_label = None

            if isinstance(region, str) and region in base_name_to_regions:
                resolved_regions = sort_regions(base_name_to_regions[region])
                region_label = self.region_definitions.get(region, {}).get("region_label")
            elif isinstance(region, str) and region in self.region_definitions:
                if region in single_region_names:
                    resolved_regions = [region]
                else:
                    resolved_regions = sort_regions(base_name_to_regions.get(region, [region]))
                region_label = self.region_definitions[region].get("region_label")
            else:
                try:
                    numeric_region = int(region)
                except (TypeError, ValueError):
                    self.loggers.errors(f"Unknown region entry: {region}")

                if numeric_region in user_input_to_regions:
                    side_regions = [region_name
                                    for region_name in user_input_to_regions[numeric_region]
                                    if self.region_definitions[region_name].get("side") in ("L", "R")]
                    resolved_regions = sort_regions(side_regions or user_input_to_regions[numeric_region])
                    region_label = numeric_region
                elif numeric_region in label_to_region:
                    resolved_regions = [label_to_region[numeric_region]]
                    region_label = numeric_region
                else:
                    self.loggers.errors(f"Unknown region input or label: {numeric_region}")

            if region_label is not None:
                self.region_labels.append(region_label)

            for region_name in resolved_regions:
                if region_name not in self.regions:
                    self.regions.append(region_name)

        required_solver_regions = ["cerebrumGM_L",
                                   "cerebrumGM_R",
                                   "cerebrumWM_L",
                                   "cerebrumWM_R",
                                   "cerebellumGM_L",
                                   "cerebellumGM_R",
                                   "cerebellumWM_L",
                                   "cerebellumWM_R",
                                   "brainstem_L",
                                   "brainstem_R"]
        for region_name in required_solver_regions:
            if region_name not in self.region_definitions:
                self.loggers.errors(f"Required solver region is not defined: {region_name}")
            if region_name not in self.regions:
                self.regions.append(region_name)

        self.parameters["regions"] = self.regions

    def stage_mesh(self):
        """
        Stage a VTK mesh for mapping, or a prepared BIT/VTK mesh for modelling.
        """
        mapping = self.parameters["run_mesh_mapping"]
        files = self.resolve_files("mesh", (".vtk", ".bit"))
        # Prefer the prepared solver mesh only when mapping is skipped.
        eligible = [path for path in files if path.endswith(".bit")] if not mapping else []
        if not eligible:
            eligible = [path for path in files if path.endswith(".vtk")]
        canonical = [path for path in eligible if os.path.basename(path) in ("global.vtk", "global.bit")]
        selected = canonical or eligible
        if len(selected) != 1:
            self.loggers.errors(f"Expected a unique global mesh for --mesh: {selected}")

        # Copy the selected global mesh; keep its original cell order.
        source = selected[0]
        extension = os.path.splitext(source)[1]
        self.mesh_file = os.path.join(self.mesh_dir, "global" + extension)
        self.copy_input(source, self.mesh_file)
        if extension == ".bit":
            volume = self.parameters.get("mesh_volume_file") or os.path.join(os.path.dirname(source),
                                         "global_volume_ml.txt")
            if os.path.isfile(volume):
                self.mesh_volume_file = os.path.join(self.mesh_dir, "global_volume_ml.txt")
                self.copy_input(volume, self.mesh_volume_file)
            elif self.parameters.get("mesh_volume_file"):
                self.loggers.errors(f"Mesh volume file does not exist: {volume}")

    def stage_segmentations(self):
        """
        Stage binary or multi-label segmentations and their optional JSON mapping.
        """
        files = self.resolve_files("segmentations", (".nii", ".nii.gz", ".json", ".txt", ".tsv", ".csv"))
        # A single JSON in the list can be used as the mapping without a separate flag.
        explicit_labels = self.parameters.get("segmentation_labels")
        labels = self.resolve_files("segmentation_labels", (".json",)) if explicit_labels else []
        if not explicit_labels and not any(os.path.basename(path) == "segmentation_labels.json" for path in files):
            json_files = [path for path in files if path.endswith(".json")]
            if len(json_files) == 1:
                labels = json_files
            elif len(json_files) > 1:
                self.loggers.errors("Multiple JSON files supplied; specify --segmentation_labels explicitly")
            else:
                # A list of NIfTI paths should also stage its neighbouring label dictionary.
                candidates = {os.path.realpath(os.path.join(os.path.dirname(path), "segmentation_labels.json"))
                              for path in files if path.endswith((".nii", ".nii.gz"))}
                labels = sorted(path for path in candidates if os.path.isfile(path))
                if len(labels) > 1:
                    self.loggers.errors("Multiple neighbouring label dictionaries; "
                                        "specify --segmentation_labels explicitly")
        if labels:
            if len(labels) != 1:
                self.loggers.errors("Expected one --segmentation_labels JSON file")
            files = ([path for path in files
                     if os.path.basename(path) != "segmentation_labels.json" and path != labels[0]])
        # Copy images and optional atlas lookup tables together.
        if not any(path.endswith((".nii", ".nii.gz")) for path in files):
            self.loggers.errors("No segmentation images were supplied")
        if labels:
            # Stage the mapping separately so its original filename is not important.
            with tempfile.TemporaryDirectory(dir=self.input_dir) as staging:
                manifest = os.path.join(staging, "segmentation_labels.json")
                shutil.copy2(labels[0], manifest)
                self.stage_group(files + [manifest], self.segmentation_dir)
        else:
            self.stage_group(files, self.segmentation_dir)

    def stage_required_external_inputs(self):
        """
        Resolve external inputs based on the active consecutive stage span.
        """
        p = self.parameters
        image_stages = any(p[key] for key in ("run_preprocessing",
                             "run_registration",
                             "run_cortical_segmentation"))
        # Image and atlas are required only by stages which consume them.
        if image_stages or p["run_results_processing"]:
            self.stage_single("input_im", self.input_im, (".nii.gz",))
        if p["run_registration"] or (p["run_results_processing"] and p["register_to_mni"]):
            self.stage_single("input_atlas", self.atlas, (".nii.gz",), "/app/assets/mni_icbm152_atlas_t1.nii.gz")

        # Starting from external segmentations, surfaces or meshes.
        if p["run_surface_generation"] and not p["run_cortical_segmentation"]:
            self.stage_segmentations()
        if (p["run_mesh_mapping"] or p["run_modelling"]) and not p["run_mesh_generation"]:
            self.stage_mesh()
        needs_surfaces = p["run_mesh_generation"] or p["run_mesh_mapping"]
        needs_surfaces |= p["run_modelling"] and not p["run_mesh_mapping"] and self.mesh_file.endswith(".vtk")
        if needs_surfaces and not p["run_surface_generation"]:
            self.stage_group(self.resolve_files("surfaces", (".stl",)), self.surface_dir)

        # Modelling accepts a prepared BIT mesh or the original VTK/STL inputs.
        if p["run_modelling"]:
            if p.get("bc_is_scaled") and not p.get("bc_file"):
                self.loggers.errors("--bc_is_scaled requires an explicit --bc_file")
            if not p["run_mesh_mapping"]:
                self.stage_single("solver_labels_file", self.solver_labels_file, (".txt",))
                if self.mesh_file.endswith(".bit") and not p.get("bc_is_scaled") and not self.mesh_volume_file:
                    self.loggers.errors("A BIT mesh requires global_volume_ml.txt (or --mesh_volume_file), "
                                        "or an already scaled --bc_file with --bc_is_scaled true")
            self.stage_single("bc_file", self.bc_file, (".csv",), "/app/assets/boundary_conditions_per_ml.csv")

        # Results processing also needs detailed cell labels and a reference mask.
        if p["run_results_processing"]:
            if not p["run_mesh_mapping"]:
                self.stage_single("labels_file", self.labels_file, (".txt",))
            if not p["run_modelling"]:
                files = self.resolve_files("modelling_outputs", (".vtu",))
                final = [path for path in files if os.path.basename(path) == "outputs.vtu"]
                legacy = ([path for path in files
                          if os.path.basename(path) == f"outputs_{p['results_timestep']}.vtu"])
                selected = final or legacy
                # Explicitly named external final files are accepted; avoid accidentally selecting a
                # legacy checkpoint.
                value = p.get("modelling_outputs")
                if not selected and len(files) == 1 and isinstance(value, str) and os.path.isfile(value):
                    selected = files if not os.path.basename(files[0]).startswith("outputs_") else []
                if len(selected) != 1:
                    self.loggers.errors("Supply a unique outputs.vtu or the requested legacy timestep VTU")
                self.copy_input(selected[0], os.path.join(self.modelling_dir, "outputs.vtu"))
            if not p["run_cortical_segmentation"] and not p["run_surface_generation"]:
                self.stage_single("global_mask", self.global_mask_file, (".nii.gz",))
                image, mask = nib.load(self.input_im), nib.load(self.global_mask_file)
                if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, rtol=0, atol=1e-5):
                    self.loggers.errors("Reference image and global mask must have the same voxel grid")

    def active_interim_dirs(self):
        """
        Return the interim directories owned by the enabled stages.

        Returns:
        ---
        list: Directory paths for the selected stages.
        """
        stages = {"run_preprocessing": "preprocessing", "run_registration": "registration",
                  "run_cortical_segmentation": "segmentations", "run_surface_generation": "surface_generation",
                  "run_mesh_generation": "mesh_generation", "run_mesh_mapping": "mesh_mapping",
                  "run_modelling": "modelling", "run_results_processing": "results_processing"}
        return [os.path.join(self.interim_dir, name) for flag, name in stages.items() if self.parameters[flag]]

    def clear_active_interims(self):
        """
        Remove intermediates belonging to the selected stages only.
        """
        for directory in self.active_interim_dirs():
            if os.path.isdir(directory):
                shutil.rmtree(directory)

    def reset_active_outputs(self):
        """
        Clear outputs only for enabled stages after external inputs are staged.
        """
        # Avoid deleting inputs from completed stages when restarting a run.
        stages = {"run_cortical_segmentation": "segmentations", "run_surface_generation": "surfaces",
                  "run_mesh_generation": "meshes", "run_mesh_mapping": "labels",
                  "run_modelling": "modelling", "run_results_processing": "results_plots"}
        for flag, name in stages.items():
            directory = os.path.join(self.output_dir, name)
            if self.parameters[flag] and os.path.isdir(directory):
                shutil.rmtree(directory)
        self.clear_active_interims()
        # A mapping rerun must not leave a prepared solver mesh from older labels.
        if self.parameters["run_mesh_mapping"] and not self.parameters["run_mesh_generation"]:
            for name in ("global.bit", "global_volume_ml.txt"):
                path = os.path.join(self.output_dir, "meshes", name)
                if os.path.isfile(path):
                    os.remove(path)
        if self.parameters["run_cortical_segmentation"]:
            path = os.path.join(self.log_dir, "segmentation.log")
            if os.path.isfile(path):
                os.remove(path)

        # Remove stale summary files only when results are being regenerated.
        if self.parameters["run_results_processing"]:
            for name in ("results.csv", "summary.csv"):
                path = os.path.join(self.output_dir, name)
                if os.path.isfile(path):
                    os.remove(path)

    def prepare_inputs(self):
        """
        Validate stage configuration and prepare the required inputs.
        """
        self.loggers.plugin_log("Preparing inputs")
        self.define_paths()
        self.validate_pipeline_steps()
        self.resolve_regions()
        self.stage_required_external_inputs()

        # Check the key external surface dependencies before deleting stage outputs.
        if self.parameters["run_surface_generation"]:
            return
        required = set()
        if self.parameters["run_mesh_generation"]:
            required.add("global")
            if self.parameters["generate_region_meshes"]:
                required.update(region for region in self.regions if region not in ("global",
                                                                                    "wholebrain",
                                                                                    "ventricles"))
        if self.parameters["run_mesh_mapping"]:
            required.add("wholebrain")
            excluded = {"global",
                        "wholebrain",
                        "ventricles",
                        "cerebrum_L",
                        "cerebrum_R",
                        "cerebellum_L",
                        "cerebellum_R",
                        "brainstem"}
            required.update(region for region in self.regions if region not in excluded)
        if (self.parameters["run_modelling"]
            and (self.parameters["run_mesh_mapping"]
            or self.mesh_file.endswith(".vtk"))):
            required.update(("global", "wholebrain", "ventricles"))
        for region in sorted(required):
            if not os.path.isfile(os.path.join(self.surface_dir, region + ".stl")):
                self.loggers.errors(f"Missing required surface: {region}.stl")
