# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading meshes: STL (binary and ASCII), OBJ (turned upright when
it has Y up), the build of a 3MF; writing a binary STL."""

from __future__ import annotations

import logging
import re
import struct
import tempfile
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from .mesh import Mesh, _index, merge_meshes

PathLike = Union[str, Path]
logger = logging.getLogger(__name__)


def read_stl(path: PathLike) -> Mesh:
    """Read a binary or ASCII STL, welding shared vertices.

    Binary is recognised by its size (84 + 50 x the triangle count in the
    header), since binary files may begin with ``solid`` too.
    """
    data = Path(path).read_bytes()
    if len(data) >= 84:
        count = struct.unpack_from("<I", data, 80)[0]
        if len(data) == 84 + 50 * count:
            if count == 0:
                raise ValueError(f"{path}: the STL has no triangles")
            record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)),
                               ("attr", "<u2")])
            rows = np.frombuffer(data, dtype=record, count=count, offset=84)
            return _index(rows["corners"])
    text = data.decode("ascii", errors="replace")
    if not text.lstrip().lower().startswith("solid"):
        raise ValueError(f"{path}: not an STL (neither binary nor ASCII)")
    numbers = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].lower() == "vertex":
            numbers.append([float(v) for v in parts[1:4]])
    if len(numbers) % 3:
        raise ValueError(f"{path}: ASCII STL with a partial facet")
    try:
        return _index(np.asarray(numbers, dtype=np.float64).reshape(-1, 3, 3))
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from None


# --------------------------------------------------------------------------
# OBJ files (Wavefront)
# --------------------------------------------------------------------------

#: How an OBJ's up axis is chosen: ``auto`` (:func:`obj_has_y_up`), ``y``
#: (turn it to Z up) or ``z`` (take the file as it is).
OBJ_UP = ("auto", "y", "z")

#: Header comments naming a program whose OBJ export puts Y up (Autodesk's
#: ATF, Maya, 3ds Max; Blender; Cinema 4D). They only lower the bar for the
#: flat-base test; the geometry still decides (Blender can export Z up).
Y_UP_EXPORTERS = ("autodesk", "maya", "3ds max", "3dsmax", "blender", "cinema 4d")

#: A face on the lowest plane of an axis counts as base when all three
#: corners are within this of it (mm) and it faces down that axis.
OBJ_BASE_TOL = 0.05

#: The flat base on the Y side must be at least this big (square mm) ...
OBJ_MIN_BASE = 5.0

#: ... and this many times the flat base under Z (1 with a Y-up exporter).
OBJ_BASE_RATIO = 4.0


@dataclass
class ObjFile:
    """What :func:`load_obj` read: the mesh (Z up), whether it was turned
    from Y up, whether that was detected (False when ``up`` forced it), and
    the program the header names, if any."""

    mesh: Mesh
    turned: bool
    detected: bool
    exporter: Optional[str] = None

    @property
    def reason(self) -> str:
        return up_reason(self.turned, self.detected, self.exporter)


def _polygon(points: np.ndarray, idx: List[int]) -> List[Tuple[int, int, int]]:
    """Triangulate one face: a fan when convex, ear clipping otherwise.

    The polygon is projected onto the plane its Newell normal points
    furthest along; a degenerate or self-crossing one falls back to a fan.
    """
    n = len(idx)
    if n == 3:
        return [(idx[0], idx[1], idx[2])]
    p = points[idx]
    normal = np.zeros(3)
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        normal += [(a[1] - b[1]) * (a[2] + b[2]), (a[2] - b[2]) * (a[0] + b[0]),
                   (a[0] - b[0]) * (a[1] + b[1])]
    fan = [(idx[0], idx[k], idx[k + 1]) for k in range(1, n - 1)]
    drop = int(np.argmax(np.abs(normal)))
    if abs(normal[drop]) < 1e-12:
        return fan
    xy = p[:, [k for k in range(3) if k != drop]]
    # Dropping X or Z keeps the winding, dropping Y mirrors it: flip so the
    # polygon runs counter-clockwise in the projection.
    if (normal[drop] < 0) != (drop == 1):
        xy = xy[:, ::-1]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    if all(cross(xy[i - 1], xy[i], xy[(i + 1) % n]) >= -1e-12 for i in range(n)):
        return fan
    ring = list(range(n))
    out: List[Tuple[int, int, int]] = []
    while len(ring) > 3:
        for j in range(len(ring)):
            i0, i1, i2 = ring[j - 1], ring[j], ring[(j + 1) % len(ring)]
            if cross(xy[i0], xy[i1], xy[i2]) <= 1e-12:
                continue                  # a reflex or flat corner is no ear
            if any(cross(xy[i0], xy[i1], xy[k]) >= 0
                   and cross(xy[i1], xy[i2], xy[k]) >= 0
                   and cross(xy[i2], xy[i0], xy[k]) >= 0
                   for k in ring if k not in (i0, i1, i2)):
                continue
            out.append((idx[i0], idx[i1], idx[i2]))
            ring.pop(j)
            break
        else:
            return fan                    # no ear: a self-crossing face
    out.append((idx[ring[0]], idx[ring[1]], idx[ring[2]]))
    return out


def _base_area(corners: np.ndarray, normals: np.ndarray, areas: np.ndarray,
               axis: int) -> float:
    """Flat area facing down ``axis`` on that axis's lowest plane."""
    low = corners[:, :, axis].min()
    on = np.all(corners[:, :, axis] - low <= OBJ_BASE_TOL, axis=1)
    return float(areas[on & (normals[:, axis] < -0.99)].sum())


def obj_has_y_up(mesh: Mesh, exporter: Optional[str] = None) -> bool:
    """Does a mesh read from an OBJ have Y up (and so lie on its side)?

    Conservative: only when it plainly stands on its Y side. Its flat base
    (faces turned straight down -Y on its lowest Y plane) is at least
    :data:`OBJ_MIN_BASE` square mm and at least :data:`OBJ_BASE_RATIO`
    times the flat base facing -Z under it (just bigger, when the header
    names a Y-up exporter, :data:`Y_UP_EXPORTERS`). A model with no flat
    base on either side is turned only when a Y-up exporter wrote it and Y
    is its tallest extent. Anything else (a cube, a sphere, a Z-up model)
    stays as the file has it, which is what both slicers do with an OBJ.
    """
    corners = mesh.vertices[mesh.triangles]
    cross = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    normals = np.divide(cross, lengths[:, None], out=np.zeros_like(cross),
                        where=lengths[:, None] > 0)
    base_y = _base_area(corners, normals, lengths / 2, 1)
    base_z = _base_area(corners, normals, lengths / 2, 2)
    if base_y >= OBJ_MIN_BASE:
        return base_y > (1.0 if exporter else OBJ_BASE_RATIO) * base_z
    if exporter and base_z < OBJ_MIN_BASE:
        size = mesh.size
        return bool(size[1] > size[0] and size[1] > size[2])
    return False


def y_up_to_z_up(mesh: Mesh) -> Mesh:
    """Turn a Y-up mesh upright: (x, y, z) -> (x, -z, y), a quarter turn
    about X, so its front (+Z) becomes the front (-Y) and nothing mirrors."""
    v = mesh.vertices
    return Mesh(np.column_stack([v[:, 0], -v[:, 2], v[:, 1]]), mesh.triangles)


def up_reason(turned: bool, detected: bool = True,
              exporter: Optional[str] = None) -> str:
    """One sentence on how an OBJ was stood up, for people."""
    if not detected:
        return ("turned from Y up to stand upright, as asked" if turned
                else "it stands as the file has it (Z up), as asked")
    if turned:
        made = f"; {exporter} exports that way" if exporter else ""
        return (f"the file has it lying on its side (Y up{made}), so it was "
                "turned to stand upright on its flat base")
    return "it stands as the file has it (Z up)"


def load_obj(path: PathLike, up: str = "auto") -> ObjFile:
    """Read a Wavefront OBJ as a Z-up mesh, in mm (OBJ has no units).

    ``v`` lines give the points (extra values such as colours ignored),
    ``f`` lines the faces: ``i``, ``i/t``, ``i//n`` or ``i/t/n``, 1-based
    or negative (counting back from the last point so far); a polygon is
    triangulated (:func:`_polygon`). ``vt`` / ``vn``, groups, ``mtllib`` /
    ``usemtl``, lines and points are ignored, as is the ``.mtl`` file.
    Every face is one mesh, welded like an STL. ``up``: ``auto`` turns the
    mesh upright when :func:`obj_has_y_up` says the file has Y up, ``y``
    always turns it, ``z`` never.
    """
    if up not in OBJ_UP:
        raise ValueError(f"up must be one of {', '.join(OBJ_UP)}")
    path = Path(path)
    text = path.read_bytes().decode("utf-8", errors="replace")
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    points: List[List[float]] = []
    faces: List[List[int]] = []
    exporter: Optional[str] = None
    for number, line in enumerate(text.splitlines(), 1):
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        try:
            if key == "v":
                points.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif key == "f":
                count = len(points)
                idx = []
                for token in parts[1:]:
                    i = int(token.split("/", 1)[0])
                    i = i - 1 if i > 0 else count + i
                    if not 0 <= i < count:
                        raise ValueError(f"face corner {token} names no point")
                    idx.append(i)
                if len(idx) >= 3:
                    faces.append(idx)
            elif key.startswith("#") and exporter is None and not points:
                lowered = line.lower()
                for name in Y_UP_EXPORTERS:
                    if name in lowered:
                        found = re.search(r"generated by ([^)\r\n]+)", line, re.I)
                        exporter = (found.group(1).strip() if found
                                    else name.title())
                        break
        except (ValueError, IndexError) as exc:
            raise ValueError(f"{path}: line {number} is not OBJ ({exc})") from None
    if not faces:
        raise ValueError(f"{path}: the OBJ has no faces")
    vertices = np.asarray(points, dtype=np.float64)
    triangles = [tri for face in faces for tri in _polygon(vertices, face)]
    mesh = _index(vertices[np.asarray(triangles, dtype=np.int64)])
    if len(mesh.triangles) == 0:
        raise ValueError(f"{path}: the OBJ has no faces with any area")
    turned = up == "y" or (up == "auto" and obj_has_y_up(mesh, exporter))
    if turned:
        mesh = y_up_to_z_up(mesh)
    return ObjFile(mesh, turned, up == "auto", exporter)


def read_obj(path: PathLike, up: str = "auto") -> Mesh:
    """:func:`load_obj`'s mesh: a Wavefront OBJ, Z up, in mm."""
    return load_obj(path, up).mesh


#: STEP files (CAD solids, not meshes): read through cascadio.
STEP_SUFFIXES = (".step", ".stp")

#: The slicers' own STEP import tolerances (after AccessSlice): at most
#: 0.01 mm between the mesh and the true surface, 0.5 radian between
#: neighbouring facets.
STEP_LINEAR = 0.01
STEP_ANGULAR = 0.5


def read_step(path: PathLike, *, tol_linear: float = STEP_LINEAR,
              tol_angular: float = STEP_ANGULAR) -> Mesh:
    """A STEP file meshed by cascadio (OpenCASCADE, the kernel the slicers
    mesh STEP with), in the file's own units, Z up as it is. Needs the
    ``step`` extra (``pip install mesh-facts[step]``)."""
    try:
        import cascadio
    except ImportError as exc:
        raise ImportError("reading STEP needs cascadio: "
                          "pip install mesh-facts[step]") from exc
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with tempfile.TemporaryDirectory(prefix="mesh-facts-step-") as scratch:
        obj = Path(scratch) / "model.obj"
        cascadio.step_to_obj(str(path), str(obj), tol_linear=tol_linear,
                             tol_angular=tol_angular, use_colors=False)
        if not obj.is_file() or obj.stat().st_size == 0:
            raise ValueError(f"{path}: the STEP file has no solid to mesh")
        return read_obj(obj, "z")


def read_mesh(path: PathLike) -> Mesh:
    """An STL, an OBJ stood up as :func:`load_obj` decides, or a STEP
    (:func:`read_step`)."""
    suffix = Path(path).suffix.lower()
    if suffix == ".obj":
        return read_obj(path)
    if suffix in STEP_SUFFIXES:
        return read_step(path)
    return read_stl(path)


def write_stl(path: PathLike, mesh: Mesh, name: str = "mesh_facts") -> Path:
    """Write ``mesh`` as a binary STL (normals from the winding)."""
    corners = mesh.vertices[mesh.triangles].astype(np.float32)
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, lengths, out=np.zeros_like(normals),
                        where=lengths > 0).astype(np.float32)
    record = np.dtype([("normal", "<f4", 3), ("corners", "<f4", (3, 3)),
                       ("attr", "<u2")])
    rows = np.zeros(len(corners), dtype=record)
    rows["normal"] = normals
    rows["corners"] = corners
    header = str(name).encode("ascii", "replace")[:80].ljust(80, b" ")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(rows)))
        fh.write(rows.tobytes())
    return path


_CORE_NS = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
_PROD_NS = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"
_UNITS = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0,
          "meter": 1000.0, "inch": 25.4, "foot": 304.8}


def _matrix(text: Optional[str]) -> Tuple[np.ndarray, np.ndarray]:
    """A 3MF ``transform`` (12 numbers, row-vector convention) -> (A, t)."""
    if not text:
        return np.eye(3), np.zeros(3)
    values = [float(v) for v in text.split()]
    if len(values) != 12:
        raise ValueError(f"bad 3MF transform {text!r}")
    return np.array(values[:9]).reshape(3, 3), np.array(values[9:])


def _model_root(archive: zipfile.ZipFile) -> str:
    """The root model part: ``_rels/.rels``' 3dmodel target, else the default."""
    try:
        rels = ET.fromstring(archive.read("_rels/.rels"))
        for rel in rels:
            if str(rel.get("Type", "")).endswith("/3dmodel"):
                return str(rel.get("Target", "")).lstrip("/")
    except (KeyError, ET.ParseError):
        pass
    return MODEL_PATH


def _object_names(archive: zipfile.ZipFile) -> Dict[str, str]:
    """Object names from a slicer's config part (Prusa / Orca), by object id."""
    names: Dict[str, str] = {}
    for part in (CONFIG_PATH, "Metadata/model_settings.config"):
        try:
            root = ET.fromstring(archive.read(part))
        except (KeyError, ET.ParseError):
            continue
        for obj in root.iter("object"):
            for meta in obj.findall("metadata"):
                if meta.get("key") == "name" and meta.get("value") \
                        and obj.get("id") not in names:
                    names[str(obj.get("id"))] = str(meta.get("value"))
    return names


#: Volumes a slicer does not print: Orca / Bambu part subtypes and
#: PrusaSlicer volume types. Modifiers change settings inside them,
#: negative volumes cut, blockers and enforcers steer supports.
ORCA_PRINTED = "normal_part"
PRUSA_PRINTED = "ModelPart"
VOLUME_WORDS = {
    "modifier_part": "a modifier", "ParameterModifier": "a modifier",
    "negative_part": "a negative volume", "NegativeVolume": "a negative volume",
    "support_blocker": "a support blocker", "SupportBlocker": "a support blocker",
    "support_enforcer": "a support enforcer", "SupportEnforcer": "a support enforcer",
}

#: A file's support blockers and enforcers, by the file's kind ->
#: ``support-blocker`` / ``support-enforcer``.
SUPPORT_KINDS = {"support_blocker": "support-blocker", "SupportBlocker": "support-blocker",
                 "support_enforcer": "support-enforcer",
                 "SupportEnforcer": "support-enforcer"}


@dataclass
class Volume:
    """One volume of a 3MF object that is not printed (:func:`volumes`)."""

    object_id: str
    name: str
    kind: str                      # the file's subtype / volume_type
    settings: Dict[str, str] = field(default_factory=dict)

    @property
    def words(self) -> str:
        return VOLUME_WORDS.get(self.kind, self.kind)


def _volume_tables(archive: zipfile.ZipFile):
    """``(orca, prusa)``: Orca / Bambu ``{object id: {part id: subtype}}``
    and PrusaSlicer ``{object id: [(first, last, volume_type)]}``, plus
    every unprinted :class:`Volume`."""
    orca: Dict[str, Dict[str, str]] = {}
    prusa: Dict[str, List[Tuple[int, int, str]]] = {}
    unprinted: List[Volume] = []
    skip = {"name", "matrix", "source_file", "source_object_id", "source_volume_id",
            "source_offset_x", "source_offset_y", "source_offset_z", "volume_type",
            "extruder", "mesh_stat"}
    for part_name, kind in (("Metadata/model_settings.config", "orca"),
                            (CONFIG_PATH, "prusa")):
        try:
            root = ET.fromstring(archive.read(part_name))
        except (KeyError, ET.ParseError):
            continue
        for obj in root.iter("object"):
            oid = str(obj.get("id"))
            if kind == "orca":
                for part in obj.findall("part"):
                    subtype = part.get("subtype") or ORCA_PRINTED
                    orca.setdefault(oid, {})[str(part.get("id"))] = subtype
                    if subtype != ORCA_PRINTED:
                        meta = {m.get("key"): m.get("value") for m in part.findall("metadata")
                                if m.get("key")}
                        unprinted.append(Volume(oid, meta.get("name") or subtype, subtype,
                                                {k: v for k, v in meta.items()
                                                 if k not in skip and v is not None}))
            else:
                for vol in obj.findall("volume"):
                    meta = {m.get("key"): m.get("value") for m in vol.findall("metadata")
                            if m.get("key")}
                    vtype = meta.get("volume_type") or PRUSA_PRINTED
                    try:
                        first, last = int(vol.get("firstid")), int(vol.get("lastid"))
                    except (TypeError, ValueError):
                        continue
                    prusa.setdefault(oid, []).append((first, last, vtype))
                    if vtype != PRUSA_PRINTED:
                        unprinted.append(Volume(oid, meta.get("name") or vtype, vtype,
                                                {k: v for k, v in meta.items()
                                                 if k not in skip and v is not None}))
    return orca, prusa, unprinted


def volumes(path: PathLike) -> List[Volume]:
    """The volumes of a 3MF that are not printed (modifiers, negative
    volumes, support blockers and enforcers), with any settings they carry.
    They are left out of every mesh read here (:data:`SUPPORT_KINDS` names
    the support blockers and enforcers)."""
    try:
        with zipfile.ZipFile(path) as archive:
            return _volume_tables(archive)[2]
    except (zipfile.BadZipFile, OSError):
        return []


def _build_items(path: PathLike, *, every_instance: bool = False,
                 supports: Optional[List[Dict[str, Mesh]]] = None
                 ) -> List[Tuple[str, str, Mesh]]:
    """Every ``<build>`` item of a 3MF as ``[(object id, name, mesh)]``.

    ``every_instance`` False skips an object placed again (what
    :func:`read_3mf` wants); True keeps each placement, in build order, so
    the n-th item of an object is its instance n (what a Bambu / Orca
    plate's ``<model_instance>`` names). ``supports``, a list, gets one
    ``{kind: mesh}`` per item returned: its support blockers and enforcers
    (:data:`SUPPORT_KINDS`) placed as the item is, merged per kind.
    """
    path = Path(path)
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError(f"{path.name}: not a 3MF (not a zip archive)") from None
    with archive:
        root_part = _model_root(archive)
        parts: Dict[str, ET.Element] = {}

        def part(name: str) -> ET.Element:
            name = name.lstrip("/")
            if name not in parts:
                try:
                    parts[name] = ET.fromstring(archive.read(name))
                except KeyError:
                    raise ValueError(f"{path.name}: missing part {name}") from None
            return parts[name]

        def find(part_name: str, oid: str) -> ET.Element:
            for obj in part(part_name).iter(f"{{{_CORE_NS}}}object"):
                if obj.get("id") == oid:
                    return obj
            raise ValueError(f"{path.name}: no object {oid} in {part_name}")

        def scale_of(part_name: str) -> float:
            return _UNITS.get(part(part_name).get("unit", "millimeter"), 1.0)

        orca_parts, prusa_volumes, _unprinted = _volume_tables(archive)

        def triangles(part_name: str, oid: str, A: np.ndarray, t: np.ndarray,
                      depth: int = 0, side: Optional[Dict[str, list]] = None
                      ) -> List[np.ndarray]:
            if depth > 16:
                raise ValueError(f"{path.name}: components nest too deep")
            obj = find(part_name, oid)
            out: List[np.ndarray] = []
            mesh = obj.find(f"{{{_CORE_NS}}}mesh")
            if mesh is not None:
                verts = np.array(
                    [[float(v.get("x")), float(v.get("y")), float(v.get("z"))]
                     for v in mesh.iter(f"{{{_CORE_NS}}}vertex")], dtype=np.float64)
                tris = np.array(
                    [[int(f.get("v1")), int(f.get("v2")), int(f.get("v3"))]
                     for f in mesh.iter(f"{{{_CORE_NS}}}triangle")], dtype=np.int64)
                # A PrusaSlicer object is one mesh whose volumes are triangle
                # ranges: drop the ranges that are not printed.
                if depth == 0 and len(tris) and oid in prusa_volumes:
                    keep = np.ones(len(tris), dtype=bool)
                    for first, last, vtype in prusa_volumes[oid]:
                        if vtype != PRUSA_PRINTED:
                            keep[first:last + 1] = False
                            if side is not None and vtype in SUPPORT_KINDS and len(verts):
                                side.setdefault(SUPPORT_KINDS[vtype], []).append(
                                    ((verts * scale_of(part_name)) @ A + t)
                                    [tris[first:last + 1]])
                    tris = tris[keep]
                if len(verts) and len(tris):
                    out.append(((verts * scale_of(part_name)) @ A + t)[tris])
            comps = obj.find(f"{{{_CORE_NS}}}components")
            if comps is not None:
                for comp in comps.findall(f"{{{_CORE_NS}}}component"):
                    # An Orca / Bambu object's parts are its components, by id.
                    kind = orca_parts.get(oid, {}).get(str(comp.get("objectid"))) \
                        if depth == 0 else None
                    ca, ct = _matrix(comp.get("transform"))
                    sub = comp.get(f"{{{_PROD_NS}}}path") or part_name
                    if kind not in (None, ORCA_PRINTED):
                        if side is not None and kind in SUPPORT_KINDS:
                            side.setdefault(SUPPORT_KINDS[kind], []).extend(triangles(
                                sub, str(comp.get("objectid")), ca @ A,
                                (ct * scale_of(part_name)) @ A + t, depth + 1))
                        continue
                    out += triangles(sub, str(comp.get("objectid")),
                                     ca @ A, (ct * scale_of(part_name)) @ A + t,
                                     depth + 1)
            return out

        names = _object_names(archive)
        build = part(root_part).find(f"{{{_CORE_NS}}}build")
        if build is None:
            raise ValueError(f"{path.name}: no <build> in {root_part}")
        result: List[Tuple[str, str, Mesh]] = []
        seen = set()
        for item in build.findall(f"{{{_CORE_NS}}}item"):
            oid = str(item.get("objectid"))
            item_part = (item.get(f"{{{_PROD_NS}}}path") or root_part).lstrip("/")
            if (item_part, oid) in seen and not every_instance:
                continue
            seen.add((item_part, oid))
            A, t = _matrix(item.get("transform"))
            side: Dict[str, list] = {}
            soup = triangles(item_part, oid, A, t * scale_of(item_part), side=side)
            if not soup:
                continue
            obj = find(item_part, oid)
            name = obj.get("name") or names.get(oid) or f"object-{oid}"
            result.append((oid, name, _index(np.concatenate(soup))))
            if supports is not None:
                supports.append({kind: _index(np.concatenate(soups))
                                 for kind, soups in side.items() if soups})
        if not result:
            raise ValueError(f"{path.name}: the 3MF prints no objects")
        return result


def read_3mf(path: PathLike) -> List[Tuple[str, Mesh]]:
    """The objects a 3MF prints, as ``[(name, mesh)]`` in millimetres.

    One entry per distinct object in the ``<build>`` (an object placed
    several times is one entry: copies are the plate's business), with the
    build item's and every component's transform applied, so rotations and
    scales the file carries survive; the translation does not matter,
    because a plate centres every mesh. Components may live in other model
    parts (the production extension's ``p:path``, which Orca and Bambu
    write). Names come from the object's ``name``, then a slicer's config
    part, then ``object-<id>``. The file's own print settings are not read.
    """
    return [(name, mesh) for _oid, name, mesh in _build_items(path)]


MODEL_PATH = "3D/3dmodel.model"
CONFIG_PATH = "Metadata/Slic3r_PE_model.config"


def load_mesh(path: PathLike) -> Mesh:
    """An STL, an OBJ (stood up as :func:`load_obj` decides), or
    every object of a 3MF as laid out in the file, as one mesh."""
    path = Path(path)
    if path.suffix.lower() == ".3mf":
        objects = read_3mf(path)
        if not objects:
            raise ValueError(f"{path}: the 3MF prints no objects")
        return merge_meshes([mesh for _, mesh in objects])
    return read_mesh(path)
