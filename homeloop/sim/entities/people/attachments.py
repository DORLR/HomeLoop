from pxr import Gf


class CarriedObject:
    arms = "carry"
    handover_arms = "carry"

    def __init__(self, item, bounds, animation, joint, joint_offset=Gf.Vec3d(0.0)):
        self.object = item
        self.animation = animation
        self.joint = joint
        self.centre_offset = bounds.GetMidpoint() - Gf.Vec3d(*item.at)
        self.bottom_offset = bounds.GetMin()[2] - item.at[2]
        self.joint_offset = joint_offset

    def position(self):
        return self.animation.joint_world_point(self.joint, self.joint_offset) - self.centre_offset

    def follow(self):
        self.object.move(self.position())

    def put_down(self, floor_z):
        x, y, _ = self.position()
        self.object.move((x, y, floor_z - self.bottom_offset))


class HangingObject(CarriedObject):
    arms = None
    handover_arms = "offer"

    def __init__(self, item, bounds, animation, joint):
        super().__init__(item, bounds, animation, joint)
        self.handle = next(grasp.frame.ExtractTranslation() for grasp in item.grasps if grasp.kind == "hook")

    def position(self):
        grip = self.animation.joint_world_point(self.joint, Gf.Vec3d(0.0))
        return grip - Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), self.object.yaw_deg).TransformDir(self.handle)
