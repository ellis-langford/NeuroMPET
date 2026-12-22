"""Configure and run the NeuroMPET processing pipeline."""

import os
import sys

# Allow project imports when this file is executed directly
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

# Processing imports
from src.core.inputs import Inputs
from src.core.image_prep import ImagePrep
from src.core.registration import Registration
from src.core.cortical_seg import CorticalSeg
from src.core.surface_generation import SurfaceGen
from src.core.mesh_generation import MeshGen
from src.core.mesh_map import MeshMap
from src.core.solver import Solver
from src.core.results_processing import ResultsProcessor
from config.region_definitions import REGION_GROUPS

# Import configuration and logging utilities
from src.utils import BaseCog, Loggers


class NeuroMPET(BaseCog):
    """Coordinate configuration and execution of the processing stages."""

    def __init__(self, **kwargs):
        """Initialise logging, parameters and region definitions."""
        super().__init__(**kwargs)

        # Initialise the logger
        self.loggers = Loggers()

        # Combine configuration definitions before resolving CLI/properties values
        config_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config")
        configs = ["core",
                   "preprocessing",
                   "registration",
                   "segmentation",
                   "surfacegen",
                   "meshgen",
                   "meshmap",
                   "modelling",
                   "results"]
        config = {"NAME": "NeuroMPET", "PARAMETERS": {}}
        for name in configs:
            config["PARAMETERS"].update(self.load_config(os.path.join(config_dir,
                                                                    f"{name}_config.py"))["PARAMETERS"])
        self.parameters = self.load_parameters(config=config)

        # Give the logger access to resolved runtime parameters.
        self.loggers.parameters = self.parameters
        self.region_definitions = self.flatten_region_definitions(REGION_GROUPS)

    def flatten_region_definitions(self, region_groups):
        """
        Flatten grouped region definitions into pipeline region definitions.

        Parameters:
        ---
        region_groups (dict): Dictionary of grouped region definitions.

        Returns:
        ---
        dict: Flattened dictionary of region definitions with unique keys.
        """
        # Flatten region definitions into a single dictionary with unique keys for each region.
        flat_definitions = {}
        for base_region, group_definition in region_groups.items():
            # Extract the user_input and both subsections from the group definition
            user_input = group_definition.get("user_input")
            both_definition = group_definition.get("both")

            # Flatten each subsection of the group definition into a single dictionary entry
            for subsection, definition in group_definition.items():
                if subsection == "user_input":
                    continue

                region_name = base_region if subsection == "both" else f"{base_region}_{subsection}"
                flat_definition = definition.copy()

                # Add user_input
                if user_input is not None:
                    flat_definition["user_input"] = user_input

                # Add subsection information for left/right regions
                if subsection in ("L", "R"):
                    flat_definition["side"] = subsection

                    # NextBrain uses the same native label IDs on each side; inherit the atlas
                    # label from the overall region and resolve the hemisphere via the mapping
                    if (both_definition
                        and both_definition.get("nextbrain_labels")
                        and not flat_definition.get("combine_regions")
                        and not flat_definition.get("subtract_regions")):
                        flat_definition["region_type"] = "segmentation"
                        flat_definition["nextbrain_labels"] = both_definition["nextbrain_labels"]

                flat_definitions[region_name] = flat_definition

        return flat_definitions

    def run_pipeline(self):
        """
        Run the enabled pipeline stages in order.
        """
        # Remove previous execution and error logs and the success marker
        self.loggers.tidy_up_logs()
        self.loggers.plugin_log(f"{self.config['NAME']} - Starting execution: "
                                f"{self.loggers.now_time()}")

        # Create working directories
        self.input_dir = os.path.join(self.base_dir, "inputs")
        self.interim_dir = os.path.join(self.base_dir, "interim_outputs")
        self.log_dir = os.path.join(self.base_dir, "logs")
        self.output_dir = os.path.join(self.base_dir, "outputs")

        for _dir in [self.input_dir,
                     self.interim_dir,
                     self.log_dir,
                     self.output_dir]:
            os.makedirs(_dir, exist_ok=True)

        # Record parameters
        self.loggers.log_options(self.parameters)

        # SynthSeg/FreeSurfer environment variables
        self.synthseg_env = os.environ.copy()
        self.synthseg_env["SUBJECTS_DIR"] = self.base_dir

        # Prepare inputs
        input_prepper = Inputs(self)
        input_prepper.prepare_inputs()

        # Clear only outputs/interims owned by enabled stages after staging inputs.
        input_prepper.reset_active_outputs()

        # Preprocess input image
        if self.parameters["run_preprocessing"]:
            preprocessor = ImagePrep(input_prepper)
            preprocessor.run_preprocessing()
            del preprocessor

        # Register input image
        if self.parameters["run_registration"]:
            registration = Registration(input_prepper)
            registration.run_registration()
            del registration

        # Segment input image
        if self.parameters["run_cortical_segmentation"]:
            cortical_seg = CorticalSeg(input_prepper)
            cortical_seg.run_cortical_seg()
            del cortical_seg

        # Generate surfaces
        if self.parameters["run_surface_generation"]:
            surface_gen = SurfaceGen(input_prepper)
            surface_gen.run_surface_gen()
            del surface_gen

        # Generate tetrahedral mesh
        if self.parameters["run_mesh_generation"]:
            mesh_gen = MeshGen(input_prepper)
            mesh_gen.run_mesh_gen()
            del mesh_gen

        # Map mesh to obtain ROI labels and scalar maps
        if self.parameters["run_mesh_mapping"]:
            mapper = MeshMap(input_prepper)
            mapper.run_mapping()
            del mapper

            # Prepare the solver mesh while its boundary surfaces are available.
            modeller = Solver(input_prepper)
            if modeller.has_boundary_surfaces():
                input_prepper.mesh_file, input_prepper.mesh_volume_file = modeller.prepare_model_mesh()
            elif self.parameters["run_modelling"]:
                self.loggers.errors("Modelling requires global, wholebrain "
                                    "and ventricles STL surfaces")
            else:
                self.loggers.plugin_log("No prepared BIT mesh: global/ventricles "
                                        "boundary surfaces were not supplied")
            del modeller

        # Run MPET modelling
        if self.parameters["run_modelling"]:
            modeller = Solver(input_prepper)
            modeller.run_modelling()

        # Post-process modelling outputs
        if self.parameters["run_results_processing"]:
            results_processor = ResultsProcessor(input_prepper)
            results_processor.run_results_processing()

        # Keep final stage outputs; remove only interims produced by this run.
        if not self.parameters["keep_interims"]:
            input_prepper.clear_active_interims()

        # Complete
        self.loggers.plugin_log(f"{self.config['NAME']} - Execution complete: "
                                f"{self.loggers.now_time()}")
        self.loggers.log_success()
