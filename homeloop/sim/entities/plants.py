from pxr import Usd, UsdGeom

from homeloop.sim.entities.furniture import Furniture


class Plant(Furniture):
    def __init__(self, moisture=1.0, **fields):
        super().__init__(**fields)
        self.moisture = moisture

    def pour_point(self):
        return tuple(UsdGeom.Xformable(self.prim.GetChild("pour")).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
