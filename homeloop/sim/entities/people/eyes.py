import numpy as np
from pxr import Usd, UsdGeom, UsdSkel
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

EYES = ("L_Eye", "R_Eye")
LID_REACH = 2.0


class Eyes:
    """Shuts a character's eyes by texturing each eyeball with the lid its face texture paints behind it."""

    def __init__(self, person, animation):
        joints = list(animation.skeleton.GetJointsAttr().Get())
        eyes = [animation.rig.index(eye) for eye in EYES]
        mesh, owner = eyeball_mesh(person, joints, eyes)
        self.texcoords = texcoord_primvar(mesh)
        authored = (self.texcoords.Get(), self.texcoords.GetIndices() if self.texcoords.IsIndexed() else None)
        self.looks = {True: authored, False: (lidded(UsdGeom.Mesh(mesh), self.texcoords, owner, eyes), None)}

    def open(self, is_open):
        values, indices = self.looks[is_open]
        self.texcoords.Set(values)
        if indices is None:
            self.texcoords.BlockIndices()
        else:
            self.texcoords.SetIndices(indices)


def eyeball_mesh(person, joints, eyes):
    for prim in Usd.PrimRange(person):
        binding = UsdSkel.BindingAPI(prim)
        skinned = binding.GetJointIndicesPrimvar()
        if not prim.IsA(UsdGeom.Mesh) or not skinned.IsDefined() or skinned.GetInterpolation() != UsdGeom.Tokens.vertex:
            continue
        width = skinned.GetElementSize()
        indices = np.asarray(binding.GetJointIndicesAttr().Get()).reshape(-1, width)
        weights = np.asarray(binding.GetJointWeightsAttr().Get()).reshape(-1, width)
        order = binding.GetJointsAttr().Get()
        to_skeleton = np.array([joints.index(joint) for joint in order]) if order else np.arange(len(joints))
        owner = to_skeleton[indices[np.arange(len(indices)), weights.argmax(axis=1)]]
        if np.isin(eyes, owner).all():
            return prim, owner
    raise ValueError(f"{person.GetPath()} has no mesh skinned to both eye joints")


def texcoord_primvar(mesh):
    found = [primvar for primvar in UsdGeom.PrimvarsAPI(mesh).GetPrimvars() if primvar.GetTypeName().role == "TextureCoordinate"]
    if len(found) != 1:
        raise ValueError(f"{mesh.GetPath()} needs one texture coordinate set, not {len(found)}")
    return found[0]


def lidded(mesh, texcoords, owner, eyes):
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=float)
    uv = np.asarray(texcoords.ComputeFlattened(), dtype=float)
    corners = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    per_corner = texcoords.GetInterpolation() == UsdGeom.Tokens.faceVarying
    vertex = corners if per_corner else np.arange(len(points))
    island = islands(uv, np.arange(len(corners)) if per_corner else corners, mesh.GetFaceVertexCountsAttr().Get())
    shut = uv.copy()
    for eye in eyes:
        ball = points[owner == eye]
        centre = ball.mean(axis=0)
        reach = LID_REACH * np.linalg.norm(ball - centre, axis=1).mean()
        near = ~np.isin(owner[vertex], eyes) & (np.linalg.norm(points[vertex] - centre, axis=1) < reach)
        lid = near & (island == np.bincount(island[near]).argmax())
        axes = np.linalg.svd(points[vertex[lid]] - centre)[2][:2]
        fit = np.linalg.lstsq(on_plane(points[vertex[lid]], centre, axes), uv[lid], rcond=None)[0]
        inside = owner[vertex] == eye
        shut[inside] = on_plane(points[vertex[inside]], centre, axes) @ fit
    return shut


def on_plane(points, centre, axes):
    return np.c_[(points - centre) @ axes.T, np.ones(len(points))]


def islands(uv, corner_element, counts):
    slot = np.unique(uv, axis=0, return_inverse=True)[1].ravel()
    corner = slot[corner_element]
    ends = np.cumsum(counts)
    following = np.arange(1, len(corner) + 1)
    following[ends - 1] = ends - np.asarray(counts)
    size = slot.max() + 1
    graph = coo_matrix((np.ones(len(corner)), (corner, corner[following])), shape=(size, size))
    return connected_components(graph, directed=False)[1][slot]
