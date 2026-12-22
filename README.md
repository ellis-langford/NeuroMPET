<div align="center">
  <img src="./assets/neuro_mpet_logo.png" width="700">
  <br><br>
  <p align="center"><strong>Neuro Multiple-Network Poroelastic Theory: Image-to-Model Pipeline</strong></p>
</div>

<div align="center" style="display: flex; justify-content: center; gap: 10px; flex-wrap: wrap; margin-top: 10px;">
  <a href="https://profiles.ucl.ac.uk/101480-ellis-langford"><img src="https://custom-icon-badges.demolab.com/badge/UCL Profile-purple?logo=ucl" alt="UCL Profile"></a>
  <a href="https://orcid.org/0009-0006-1269-2632"><img src="https://img.shields.io/badge/ORCiD-green?logo=orcid&logoColor=white" alt="ORCiD"></a>
  <a href="https://github.com/ellis-langford"><img src="https://img.shields.io/badge/GitHub-%23121011.svg?logo=github&logoColor=white" alt="GitHub"></a>
  <a href="https://uk.linkedin.com/in/ellis-langford-8333441ab"><img src="https://custom-icon-badges.demolab.com/badge/LinkedIn-0A66C2?logo=linkedin-white&logoColor=fff" alt="LinkedIn"></a>
</div>

## Introduction

NeuroMPET is an image-to-model pipeline for subject-specific modelling of cerebral fluid dynamics in the brain.

The pipeline consists of the following stages:
- Preprocessing
- Registration
- Cortical Segmentation
- Ventricular Segmentation
- Surface Generation
- Mesh Generation
- Mesh Mapping
- Modelling
- Results Processing

The core solver code was developed by Liwei Guo (liwei.guo@ucl.ac.uk) and Yiannis Ventikos (y.ventikos@ucl.ac.uk) at University College London. The core solver code is not published in this GitHub repository. To request access to the MPET solver core code, please contact Ellis Langford (ellis.langford.19@ucl.ac.uk).


## Requirements

To run the NeuroMPET pipeline successfully, please ensure the following requirements are met:

**Ubuntu 22.04 + Docker 27.3.1 + Python 3.10**<br>
*(other versions may be compatible but have not been tested)*


## Installation & Quick Start

To install the necessary components for NeuroMPET, please follow the steps below:

► Either, pull the Docker image (once published):

  ```bash
  docker pull elangford/phd:neuro_mpet_v3
  ```

► Or clone the code from the GitHub repo and build image yourself:
  
  ```bash
  git clone https://github.com/ellis-langford/NeuroMPET.git
  cd NeuroMPET
  # Supply the authorised MPET source and FreeSurfer licence locally.
  # One-time: populate requirements.txt from the reference environment.
  python3 tools/freeze_requirements.py
  docker build -t elangford/phd:neuro_mpet_v3 .
  ```
  
The complete Python environment is stored in `requirements.txt` (including pip,
JupyterLab and transitive dependencies). The one-time export above reads the
existing `elangford/phd:neuro_mpet_v2` image only to recover exact installed
versions; the v3 Docker build itself does not use that image. Alternatively, if
you already have a pip freeze export, run
`python3 tools/freeze_requirements.py --freeze-file requirements.lock.txt`.
Commit the resulting `requirements.txt`; subsequent builds need only the Docker
build command. If versions differ from the current direct pins, the helper
reports the mismatch without replacing the file.

The active configuration and logging helpers are included locally in `src/utils.py`. The Dockerfile
does not clone ImageUtils. Their implementation and licence are retained from
the supplied repository.

► Launch a docker container from the NeuroMPET docker image:
  
  ```bash
  docker run -it -v /path/to/data:/path/to/data elangford/phd:neuro_mpet_v3 bash
  ```

► Edit the example properties file to suit your requirements:
  
  ```bash
  nano example_properties_file.json
  ```

► Navigate to your chosen output directory:
  
  ```bash
  cd /output_dir
  ```

► Run the pipeline:
  
  ```bash
  python3.10 /app/src/main.py --input_im /path/to/input_image.nii.gz --props_fpath /path/to/properties_file.json
  ```

## Modular execution

Enable one stage or a consecutive range of stages in the properties JSON. Supply only the external inputs needed by that range; stages inside the range consume the outputs of preceding stages automatically. Completed stages outside the range are preserved when restarting in the same subject directory. Rerunning an enabled stage replaces its previous generated outputs. See [MODULAR_PIPELINE.md](MODULAR_PIPELINE.md) for exact restart examples and the stage input/output contract.

Core options: `use_gpu` (default `false`) and `keep_interims` (default `true`). Set `keep_interims` to `false` to remove interims for the enabled stages after successful execution; final outputs and logs remain. The default modelling run still performs 50 waveforms of 10 timesteps each.

## Pipeline Modules & Options
`Preprocessing`<br>
► image_prep.py<br>
► Executed with the *--run_preprocessing* flag<br>
► Inputs:<br>
   > *--input_im*: path to input NIfTI image<br>

► Optional Parameters:
   > *--reset_origin*: reset image origin (default: True)<br>
   > *--normalise_intensities*: normalise image intensities (default: true)<br>
   > *--rescale_max*: maximum value to use in rescaling (default: 1000)<br>
   > *--n4_bias_correct*: perform N4 bias correction (default: true)<br>

***
`Registration`<br>
► registration.py<br>
► Executed with the *--run_registration* flag<br>
► Inputs:<br>
   > *--input_im*: path to input NIfTI image<br>
   > *--input_atlas* (optional): atlas to register input image to (default: MNI atlas)<br>

► Other Parameters:<br>
   > *--reg_type*: type of registration, must match ANTs registration options (default: Affine)<br>

***
`Cortical Segmentation`<br>
► cortical_seg.py<br>
► Executed with the *--run_cortical_segmentation* flag<br>
► Inputs:<br>
   > *--input_im*: path to input NIfTI image<br>

► Other Parameters:<br>
   > *--use_gpu* (core option): run SynthSeg and NextBrain using GPU (default: False)<br>
   > *--retain_multilabel_segmentations*: retain atlas label images (default: true)<br>
   > *--save_region_masks*: also save requested individual binary masks (default: false)<br>

The default output is `synthseg.nii.gz`, `nextbrain.nii.gz` when NextBrain is needed, `segmentation_labels.json`, `ventricles.nii.gz` and `global.nii.gz`. Brainstem lateralisation is stored in SynthSeg as labels 16001 (left) and 16002 (right), replacing label 16 when lateralisation is required. NextBrain preserves each original hemisphere mask in one 3D image using distinct label IDs, including separate IDs for overlapping label pairs. All are on the segmentation input MRI grid. The generated `segmentation_labels.json` contains one entry per region (e.g. `"hippocampus_L": {"source": "synthseg", "labels": [17]}`); the IDs are the actual voxel labels in the saved atlas, not NeuroMPET mesh or solver labels. Individual regional masks are extracted in memory. If multi-label retention is disabled, required binary masks are saved automatically. NextBrain and registration interims use `interim_outputs/segmentations`; retention is controlled by `keep_interims`. Logs remain available.

***
`Ventricular Segmentation`<br>
► Manual refinement of SynthSeg mask with ITK-SNAP<br>
► Currently, the ventricle segmentations produced by SynthSeg are disjointed and require manual fixing<br>
► Future work will implement improved ventricular segmentation to remove this manual step<br>
► Edit `outputs/segmentations/ventricles.nii.gz`, then restart at surface generation using the segmentation directory. The binary ventricular mask takes precedence over atlas labels and the global mask is refreshed automatically.<br>

***
`Surface Generation`<br>
► surface_generation.py<br>
► Executed with the *--run_surface_generation* flag<br>
► Inputs:<br>
   > *--segmentations*: a folder, comma-separated paths or JSON list of multi-label images, label JSON and/or legacy binary masks<br>
   > *--segmentation_labels* (optional): a region-to-source label mapping JSON (automatically included if found beside the supplied images)<br>

***
`Mesh Generation`<br>
► mesh_generation.py<br>
► Executed with the *--run_mesh_generation* flag<br>
► Inputs:<br>
   > *--surfaces*: a folder, comma-separated paths or JSON list of .stl surface files<br>

► Other Parameters:<br>
   > *--target_global_elements*: target tetrahedral element count for the global mesh (default: 2_500_000)<br>
   > *--tolerance*: tolerance fraction for actual elements vs target elements (default: 0.2)<br>
   > *--mesh_iterations*: maximum number of iterations to attempt during meshing (default: 50)<br>
   > *--generate_region_meshes*: generate regional meshes in addition to the global mesh (default: false)<br>

***
`Mesh Mapping`<br>
► mesh_map.py<br>
► Executed with the *--run_mesh_mapping* flag<br>
► Inputs:<br>
   > *--mesh*: global .vtk file, folder or list of meshes containing the global mesh<br>
   > *--surfaces*: a folder, comma-separated paths or JSON list of .stl surface files<br>

***
`MPET Solver`<br>
► solver.py<br>
► Executed with the *--run_modelling* flag<br>
► Inputs:<br>
   > *--mesh*: prepared `global.bit` (with `global_volume_ml.txt` beside it) or the original global .vtk mesh<br>
   > *--surfaces*: required only for a .vtk mesh, containing global.stl, wholebrain.stl and ventricles.stl<br>
   > *--mesh_volume_file* (optional): override the automatically detected volume metadata file<br>
   > *--bc_is_scaled*: true only if an explicitly provided BC file is already scaled to the brain volume<br>
   > *--solver_labels_file*: path to a solver ROI label .txt file<br>
   > *--bc_file* (optional): path to a boundary condition .csv file<br>

► Other Parameters:<br>
   > *--timestep_size*: size of timestep (default: 0.1)<br>
   > *--waveform_timesteps*: number of time steps per boundary condition waveform (default: 10)<br>
   > *--num_waveforms*: number of total boundary condition waveforms to use to ensure steady-state reached (default: 50)<br>
   > *--output_timestep_interval*: interval between VTU checkpoints (default: 100). On successful completion, the final numbered VTU is renamed `outputs.vtu` and earlier numbered files are deleted. Failed solves retain the checkpoints.<br>

***
`Results Processing`<br>
► results_processing.py<br>
► Executed with the *--run_results_processing* flag<br>
► Inputs:<br>
   > *--modelling_outputs*: final `outputs.vtu`, a folder or list containing the final modelling output<br>
   > *--input_im*: input image in the same space as the global mask<br>
   > *--global_mask*: path to a global binary mask<br>
   > *--labels_file*: path to a detailed ROI region-label .txt file used for region-wise results processing<br>

► Other Parameters:<br>
   > *--results_timestep*: legacy numbered VTU fallback timestep only (default: 500)<br>
   > *--volume_weighted_results*: compute regional results using tetrahedral volume weighting (default: true)<br>
   > *--register_to_mni*: register the final image and result NIfTI files to the MNI atlas (default: false)<br>
   > *--results_max_dist_mm*: maximum voxel-to-mesh distance to use in generation of NIfTI maps (default: 3.0)<br>


## Output Structure

The output directory structure is as follows:

```
Output directory
├── inputs
├── interim_outputs
│   ├── preprocessing
│   ├── registration
│   ├── segmentations
│   ├── surface_generation
│   ├── mesh_generation
│   ├── mesh_mapping
│   ├── modelling
│   └── results_processing
├── outputs
│   ├── image.nii.gz
│   ├── segmentations
│   ├── surfaces
│   ├── meshes
│   │   ├── global.vtk
│   │   ├── global.bit
│   │   └── global_volume_ml.txt
│   ├── labels
│   ├── modelling
│   │   └── outputs.vtu
│   ├── results.csv
│   ├── summary.csv
│   └── results_plots
├── logs
├── results.txt
└── errors.txt
```
<br>
► `inputs:` contains a copy of the input images<br>
► `interim_outputs`: contains copies of files with various stages of processing applied<br>
► `logs:` contains a plugin log (log.txt) and a record of the inputs and parameters (options.txt)<br>
► `outputs:` contains the final output files, including meshes, labels, results tables and NIfTI result plots<br>
► `results.txt:` only produced if the pipeline executes successfully<br>
► `errors.txt:` only produced if the pipeline fails to execute successfully (contains error info)<br>


## Citation
The following papers should be cited when this code is used:
```
1. Tully, B. and Ventikos, Y. (2011).<br>
   Cerebral water transport using multiple-network poroelastic theory: application to normal pressure hydrocephalus.<br>
   Journal of Fluid Mechanics, 667:188-215.<br>
2. Guo, L., Vardakis, J. C., Lassila, T., Mitolo, M., Ravikumar, N., Chou, D., … Ventikos, Y. (2018).<br>
   Subject-specific multi-poroelastic model for exploring the risk factors associated with the early stages of Alzheimer’s disease.<br>
   Interface Focus, 8:20170019.<br>
3. Guo, L., Vardakis, J. C., Chou, D., and Ventikos, Y. (2020).<br>
   A multiple-network poroelastic model for biological systems and application to subject-specific modelling of cerebral fluid transport.<br>
   International Journal of Engineering Science, 147:103204.<br>
```

### FreeSurfer and NextBrain

The Dockerfile installs stable FreeSurfer 8.2.0 for Ubuntu 22.04 and its bundled NextBrain code. The August 2025 SuperSynth model is used internally by NextBrain; NeuroMPET still invokes SynthSeg for the regions previously assigned to SynthSeg. Both CPU and NVIDIA GPU execution are supported by the configuration; GPU execution requires passing GPU access into the container. NextBrain is requested at the input MRI voxel size (normally 1 mm), and label images are resampled using nearest-neighbour interpolation only if their grid differs. A new segmentation release or resolution may change surfaces, mesh labels and research outputs; test before cohort use.
