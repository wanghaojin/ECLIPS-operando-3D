"""Cache folders of the explicit electron-optics simulation (ea.py): electrostatic potential, valid solid angle (VSA)
and occlusion results. ea.py sets them from its --cache_dir argument (set_root)."""
import os

ROOT_PATH = None
POTENTIAL_CACHE_PATH = None
POTENTIAL_VALID_SOLID_ANGLE_PATH = None
IMAGE_CACHE_PATH = None


def set_root(root):
    """Use <root>/Cache_Potential, <root>/Cache_ValidSolidAngle and <root>/Cache_Image (created if missing)."""
    global ROOT_PATH, POTENTIAL_CACHE_PATH, POTENTIAL_VALID_SOLID_ANGLE_PATH, IMAGE_CACHE_PATH
    ROOT_PATH = root
    POTENTIAL_CACHE_PATH = os.path.join(root, "Cache_Potential")
    POTENTIAL_VALID_SOLID_ANGLE_PATH = os.path.join(root, "Cache_ValidSolidAngle")
    IMAGE_CACHE_PATH = os.path.join(root, "Cache_Image")
    for p in (POTENTIAL_CACHE_PATH, POTENTIAL_VALID_SOLID_ANGLE_PATH, IMAGE_CACHE_PATH):
        os.makedirs(p, exist_ok=True)
