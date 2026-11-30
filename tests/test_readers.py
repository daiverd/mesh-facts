# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading meshes: STL (binary, ASCII), OBJ. Copied from fab's tests
(fab/tests/test_threemf.py)."""

import struct

import numpy as np
import pytest

import mesh_facts
from mesh_facts import read_stl
from mesh_facts import Mesh

threemf = mesh_facts  # the readers' home in fab


def _box_triangles(sx, sy, sz, ox=0.0, oy=0.0, oz=0.0):
    v = [(ox + x * sx, oy + y * sy, oz + z * sz)
         for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    quads = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    tris = []
    for a, b, c, d in quads:
        tris += [(v[a], v[b], v[c]), (v[a], v[c], v[d])]
    return tris


def _ascii_stl(path, tris):
    lines = ["solid box"]
    for tri in tris:
        lines += ["  facet normal 0 0 0", "    outer loop"]
        lines += [f"      vertex {x} {y} {z}" for x, y, z in tri]
        lines += ["    endloop", "  endfacet"]
    lines.append("endsolid box")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _binary_stl(path, tris, header=b"solid but actually binary"):
    data = header.ljust(80, b" ") + struct.pack("<I", len(tris))
    for tri in tris:
        data += struct.pack("<3f", 0, 0, 0)
        for corner in tri:
            data += struct.pack("<3f", *corner)
        data += b"\0\0"
    path.write_bytes(data)
    return path



def test_ascii_stl_is_read_and_welded(tmp_path):
    mesh = read_stl(_ascii_stl(tmp_path / "a.stl", _box_triangles(10, 20, 30)))
    assert mesh.vertices.shape == (8, 3)
    assert mesh.triangles.shape == (12, 3)
    assert mesh.size.tolist() == [10, 20, 30]


def test_binary_stl_is_read_even_when_its_header_says_solid(tmp_path):
    path = _binary_stl(tmp_path / "b.stl", _box_triangles(10, 20, 30, 5, 5, 5))
    mesh = read_stl(path)
    assert mesh.vertices.shape == (8, 3)
    assert mesh.triangles.shape == (12, 3)
    lo, hi = mesh.bounds
    assert lo.tolist() == [5, 5, 5] and hi.tolist() == [15, 25, 35]


def test_both_formats_give_the_same_mesh(tmp_path):
    tris = _box_triangles(3, 4, 5)
    a = read_stl(_ascii_stl(tmp_path / "a.stl", tris))
    b = read_stl(_binary_stl(tmp_path / "b.stl", tris))
    assert np.array_equal(a.vertices, b.vertices)
    assert np.array_equal(a.triangles, b.triangles)


def test_an_empty_or_foreign_file_is_refused(tmp_path):
    empty = tmp_path / "e.stl"
    empty.write_text("solid x\nendsolid x\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no triangles"):
        read_stl(empty)
    other = tmp_path / "o.stl"
    other.write_bytes(b"PK\x03\x04 not an stl at all")
    with pytest.raises(ValueError, match="not an STL"):
        read_stl(other)


def test_centred_puts_the_footprint_on_the_origin_and_the_floor_at_zero():
    mesh = Mesh(np.array([[10.0, 20, 3], [14, 30, 3], [10, 20, 9]]),
                np.array([[0, 1, 2]]))
    lo, hi = mesh.centred().bounds
    assert lo.tolist() == [-2, -5, 0] and hi.tolist() == [2, 5, 6]



def _volume(mesh):
    c = mesh.vertices[mesh.triangles]
    return float(np.einsum("ij,ij->i", c[:, 0], np.cross(c[:, 1], c[:, 2])).sum() / 6)


def _obj(path, points, faces, header=""):
    lines = [header] if header else []
    lines += [f"v {x} {y} {z}" for x, y, z in points]
    lines += ["f " + " ".join(str(i) for i in face) for face in faces]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _pyramid(base_axis):
    """A 20 x 20 square base on the lowest plane of ``base_axis`` (1 = Y,
    2 = Z), its apex 15 mm out along that axis; outward winding."""
    if base_axis == 2:
        pts = [(0, 0, 0), (20, 0, 0), (20, 20, 0), (0, 20, 0), (10, 10, 15)]
    else:
        pts = [(0, 0, 0), (0, 0, 20), (20, 0, 20), (20, 0, 0), (10, 15, 10)]
    faces = [(4, 3, 2, 1), (1, 2, 5), (2, 3, 5), (3, 4, 5), (4, 1, 5)]
    return pts, faces


def test_obj_quads_with_texture_and_normal_indices(tmp_path):
    lines = [f"v {x} {y} {z}" for z in (0, 10) for y in (0, 20) for x in (0, 30)]
    lines += ["vt 0 0", "vn 0 0 1", "g box", "usemtl red", "mtllib box.mtl"]
    quads = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    forms = ["{}", "{}/1", "{}//1", "{}/1/1"]
    for n, quad in enumerate(quads):
        lines.append("f " + " ".join(forms[(n + k) % 4].format(i) for k, i in enumerate(quad)))
    path = tmp_path / "box.obj"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    read = threemf.load_obj(path)
    assert not read.turned and read.detected       # a box: no side wins
    assert len(read.mesh.triangles) == 12
    assert list(read.mesh.size) == [30, 20, 10]
    assert _volume(read.mesh) == pytest.approx(6000)
    assert read.reason == "it stands as the file has it (Z up)"


def test_obj_negative_indices_and_continued_lines(tmp_path):
    path = tmp_path / "neg.obj"
    path.write_text("v 0 0 0\nv 10 0 0\nv 0 10 0\nf -3 -2 \\\n -1\n"
                    "v 0 0 10\nf 1 3 -1\nf 1 -1 2\nf 2 4 3\n", encoding="utf-8")
    mesh = threemf.read_obj(path, up="z")
    assert len(mesh.triangles) == 4
    assert abs(_volume(mesh)) == pytest.approx(1000 / 6)


def test_obj_concave_ngon_is_ear_clipped(tmp_path):
    # An L-shaped prism: two concave hexagon caps and six quad walls.
    outline = [(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20)]
    pts = [(x, y, 0) for x, y in outline] + [(x, y, 5) for x, y in outline]
    faces = [tuple(range(6, 0, -1)), tuple(range(7, 13))]
    faces += [(i + 1, (i + 1) % 6 + 1, (i + 1) % 6 + 7, i + 7) for i in range(6)]
    mesh = threemf.read_obj(_obj(tmp_path / "l.obj", pts, faces))
    assert len(mesh.triangles) == 2 * 4 + 6 * 2
    assert _volume(mesh) == pytest.approx(300 * 5)  # a fan would cover 400


def test_obj_y_up_is_stood_upright(tmp_path):
    read = threemf.load_obj(_obj(tmp_path / "py.obj", *_pyramid(1)))
    assert read.turned and read.detected and read.exporter is None
    assert list(read.mesh.size) == pytest.approx([20, 20, 15])
    assert _volume(read.mesh) > 0                   # turned, not mirrored
    assert "lying on its side (Y up)" in read.reason
    # Forced either way.
    assert threemf.read_obj(tmp_path / "py.obj", up="z").size[2] == pytest.approx(20)
    forced = threemf.load_obj(tmp_path / "py.obj", up="y")
    assert forced.turned and not forced.detected and "as asked" in forced.reason
    with pytest.raises(ValueError, match="up must be"):
        threemf.load_obj(tmp_path / "py.obj", up="x")


def test_obj_z_up_stays(tmp_path):
    read = threemf.load_obj(_obj(tmp_path / "pz.obj", *_pyramid(2)))
    assert not read.turned
    assert list(read.mesh.size) == pytest.approx([20, 20, 15])
    # Y up forced on a Z-up file lays it down: what --obj-up y is for.
    assert threemf.read_obj(tmp_path / "pz.obj", up="y").size[2] == pytest.approx(20)


def test_obj_exporter_comment_decides_only_without_a_flat_base(tmp_path):
    # An octahedron, tallest along Y: no flat base anywhere.
    pts = [(10, 0, 0), (-10, 0, 0), (0, 30, 0), (0, -30, 0), (0, 0, 10), (0, 0, -10)]
    faces = [(1, 3, 5), (3, 2, 5), (2, 4, 5), (4, 1, 5),
             (3, 1, 6), (2, 3, 6), (4, 2, 6), (1, 4, 6)]
    plain = threemf.load_obj(_obj(tmp_path / "o.obj", pts, faces))
    assert not plain.turned
    blender = threemf.load_obj(_obj(tmp_path / "b.obj", pts, faces,
                                    header="# Blender v3.6.0 OBJ File: ''"))
    assert blender.turned and blender.exporter == "Blender"
    assert blender.mesh.size[2] == pytest.approx(60)
    # A Y-up exporter on a model standing on its Z base changes nothing.
    pts, faces = _pyramid(2)
    atf = threemf.load_obj(_obj(tmp_path / "a.obj", pts, faces,
                                header="# WaveFront *.obj file (generated by Autodesk ATF)"))
    assert not atf.turned and atf.exporter == "Autodesk ATF"
    pts, faces = _pyramid(1)
    atf = threemf.load_obj(_obj(tmp_path / "a.obj", pts, faces,
                                header="# WaveFront *.obj file (generated by Autodesk ATF)"))
    assert atf.turned and "Autodesk ATF exports that way" in atf.reason


def test_obj_errors(tmp_path):
    with pytest.raises(ValueError, match="no faces"):
        threemf.read_obj(_obj(tmp_path / "e.obj", [(0, 0, 0)], []))
    with pytest.raises(ValueError, match="line 4"):
        threemf.read_obj(_obj(tmp_path / "e.obj", [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                              [(1, 2, 9)]))
    with pytest.raises(ValueError, match="names no point"):
        threemf.read_obj(_obj(tmp_path / "e.obj", [(0, 0, 0), (1, 0, 0), (0, 1, 0)],
                              [(0, 1, 2)]))


def test_read_mesh_and_measure_take_an_obj(tmp_path):
    path = _obj(tmp_path / "py.obj", *_pyramid(1))
    assert threemf.read_mesh(path).size[2] == pytest.approx(15)
    facts = mesh_facts.measure(path)
    assert facts.height == pytest.approx(15) and facts.watertight
    assert facts.contact == "flat"

