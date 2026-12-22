NAME = "NeuroMPET"
PARAMETERS = {
    "retain_multilabel_segmentations": {
        "type": bool,
        "default": True,
        "help": "Retain multi-label atlas images (default: True); if False, retain required binary masks instead"
    },
    "save_region_masks": {
        "type": bool,
        "default": False,
        "help": "Also save individual binary masks (default: False); global and ventricles are always saved"
    },
}
