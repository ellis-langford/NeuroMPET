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
}
