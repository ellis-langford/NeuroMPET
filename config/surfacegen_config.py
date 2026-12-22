NAME = "NeuroMPET"
PARAMETERS = {
    "segmentations": {
        "type": str,
        "allow_list": True,
        "default": "",
        "help": "Directory, comma-separated paths or JSON list of segmentation images and optional label JSON"
    },
    "segmentation_labels": {
        "type": str,
        "default": "",
        "help": "Optional JSON mapping region names to source filenames and label IDs"
    }
}
