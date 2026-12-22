NAME = "NeuroMPET"
PARAMETERS = {
    "mesh": {
        "type": str,
        "allow_list": True,
        "default": "",
        "help": "Global mesh file, directory or list of meshes"
    },
    "surfaces": {
        "type": str,
        "allow_list": True,
        "default": "",
        "help": "Directory, comma-separated paths or JSON list of STL surface files"
    },
    "bc_file": {
        "type": str,
        "default": "",
        "help": "Path to boundary conditions (.csv) file"
    },
    "bc_is_scaled": {
        "type": bool,
        "default": False,
        "help": "Boundary conditions already scaled to brain volume; requires an explicit bc_file"
    },
    "mesh_volume_file": {
        "type": str,
        "default": "",
        "help": "Optional global_volume_ml.txt for a prepared .bit mesh; otherwise detected beside the mesh"
    },
    "solver_labels_file": {
        "type": str,
        "default": "",
        "help": "Path to solver ROI label file (required if --run_mesh_mapping is False)"
    },
    "timestep_size": {
        "type": float,
        "default": 0.1,
        "help": "Size of timestep (default: 0.1)"
    },
    "waveform_timesteps": {
        "type": int,
        "default": 10,
        "help": "Number of time steps per boundary condition waveform (default: 10). "
                + "e.g. Waveform length = waveform_timesteps * timestep_size"
    },
    "num_waveforms": {
        "type": int,
        "default": 50,
        "help": "Number of total boundary condition waveforms to use to ensure steady-state reached (default: 50). "
                + "e.g. Total timesteps = waveform_timesteps * num_waveforms"
    },
    "output_timestep_interval": {
        "type": int,
        "default": 100,
        "help": "Interval between VTU checkpoints (default: 100); only the final VTU is retained on success"
    },
}
