# SPDX-License-Identifier: GPL-3.0-or-later
"""Reading a 3MF's build: units, transforms, components, names, and the
volumes that are not printed (a PrusaSlicer modifier, an Orca support
blocker) left out of the mesh."""

import zipfile

import numpy as np
import pytest

import mesh_facts as mf

CORE = "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"
PROD = "http://schemas.microsoft.com/3dmanufacturing/production/2015/06"


def cube_xml(size, x=0.0, y=0.0, z=0.0, first_vertex=0):
    """A cube's vertices and triangles as 3MF XML, its vertex indices from
    ``first_vertex`` (so several cubes can share one object's mesh)."""
    s = size
    corners = [(x + a * s, y + b * s, z + c * s)
               for c in (0, 1) for b in (0, 1) for a in (0, 1)]
    faces = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4),
             (2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    verts = "".join(f'<vertex x="{a}" y="{b}" z="{c}"/>' for a, b, c in corners)
    tris = "".join(f'<triangle v1="{i + first_vertex}" v2="{j + first_vertex}" '
                   f'v3="{k + first_vertex}"/>' for i, j, k in faces)
    return verts, tris


def model(resources, build, unit="millimeter"):
    return (f'<?xml version="1.0" encoding="UTF-8"?><model unit="{unit}" '
            f'xmlns="{CORE}" xmlns:p="{PROD}"><resources>{resources}</resources>'
            f'<build>{build}</build></model>')


def write(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return path


def test_units_and_the_item_transform_are_applied(tmp_path):
    verts, tris = cube_xml(1)
    path = write(tmp_path / "cm.3mf", {"3D/3dmodel.model": model(
        f'<object id="1" type="model" name="block"><mesh><vertices>{verts}</vertices>'
        f'<triangles>{tris}</triangles></mesh></object>',
        '<item objectid="1" transform="2 0 0 0 1 0 0 0 1 5 0 0"/>', unit="centimeter")})
    [(name, mesh)] = mf.read_3mf(path)
    assert name == "block"
    assert mesh.size == pytest.approx((20, 10, 10))     # 1 cm, stretched 2x in X
    assert mesh.bounds[0] == pytest.approx((50, 0, 0))  # moved 5 cm


def test_components_are_followed_and_placed(tmp_path):
    verts, tris = cube_xml(10)
    path = write(tmp_path / "parts.3mf", {"3D/3dmodel.model": model(
        f'<object id="1" type="model"><mesh><vertices>{verts}</vertices>'
        f'<triangles>{tris}</triangles></mesh></object>'
        '<object id="2" type="model" name="pair"><components>'
        '<component objectid="1"/>'
        '<component objectid="1" transform="1 0 0 0 1 0 0 0 1 20 0 0"/>'
        '</components></object>',
        '<item objectid="2"/>')})
    [(name, mesh)] = mf.read_3mf(path)
    assert name == "pair" and mesh.size == pytest.approx((30, 10, 10))
    facts = mf.measure(mesh)
    assert facts.parts == 2 and facts.watertight


def test_a_component_in_another_model_part_is_read(tmp_path):
    verts, tris = cube_xml(10)
    path = write(tmp_path / "orca.3mf", {
        "3D/Objects/object_1.model": model(
            f'<object id="1" type="model"><mesh><vertices>{verts}</vertices>'
            f'<triangles>{tris}</triangles></mesh></object>', ""),
        "3D/3dmodel.model": model(
            '<object id="2" type="model" name="badge"><components>'
            '<component p:path="/3D/Objects/object_1.model" objectid="1"/>'
            '</components></object>', '<item objectid="2"/>')})
    [(name, mesh)] = mf.read_3mf(path)
    assert name == "badge" and mesh.size == pytest.approx((10, 10, 10))


def test_a_prusaslicer_modifier_is_left_out(tmp_path):
    body_v, body_t = cube_xml(20)
    mod_v, mod_t = cube_xml(30, x=-5, y=-5, z=15, first_vertex=8)
    config = ('<?xml version="1.0" encoding="UTF-8"?><config><object id="1">'
              '<volume firstid="0" lastid="11"><metadata type="volume" key="volume_type" '
              'value="ModelPart"/></volume>'
              '<volume firstid="12" lastid="23"><metadata type="volume" key="name" '
              'value="Top modifier"/><metadata type="volume" key="volume_type" '
              'value="ParameterModifier"/><metadata type="volume" key="fill_density" '
              'value="40%"/></volume></object></config>')
    path = write(tmp_path / "prusa.3mf", {
        "3D/3dmodel.model": model(
            f'<object id="1" type="model" name="body"><mesh>'
            f'<vertices>{body_v}{mod_v}</vertices><triangles>{body_t}{mod_t}</triangles>'
            f'</mesh></object>', '<item objectid="1"/>'),
        "Metadata/Slic3r_PE_model.config": config})
    [(_, mesh)] = mf.read_3mf(path)
    assert mesh.size == pytest.approx((20, 20, 20))     # not the 30 mm slab
    [volume] = mf.volumes(path)
    assert volume.name == "Top modifier" and volume.settings == {"fill_density": "40%"}


def test_an_orca_support_blocker_is_left_out(tmp_path):
    body_v, body_t = cube_xml(20)
    block_v, block_t = cube_xml(5, x=30)
    settings = ('<?xml version="1.0" encoding="UTF-8"?><config><object id="3">'
                '<part id="1" subtype="normal_part"/>'
                '<part id="2" subtype="support_blocker"><metadata key="name" '
                'value="Blocker"/></part></object></config>')
    path = write(tmp_path / "blocker.3mf", {
        "3D/3dmodel.model": model(
            f'<object id="1" type="model"><mesh><vertices>{body_v}</vertices>'
            f'<triangles>{body_t}</triangles></mesh></object>'
            f'<object id="2" type="model"><mesh><vertices>{block_v}</vertices>'
            f'<triangles>{block_t}</triangles></mesh></object>'
            '<object id="3" type="model" name="part"><components>'
            '<component objectid="1"/><component objectid="2"/></components></object>',
            '<item objectid="3"/>'),
        "Metadata/model_settings.config": settings})
    [(_, mesh)] = mf.read_3mf(path)
    assert mesh.size == pytest.approx((20, 20, 20))
    assert [v.kind for v in mf.volumes(path)] == ["support_blocker"]


def test_load_mesh_merges_a_3mf_and_measure_takes_it(tmp_path):
    a_v, a_t = cube_xml(10)
    b_v, b_t = cube_xml(10, x=20)
    path = write(tmp_path / "two.3mf", {"3D/3dmodel.model": model(
        f'<object id="1" type="model"><mesh><vertices>{a_v}</vertices><triangles>{a_t}'
        f'</triangles></mesh></object><object id="2" type="model"><mesh><vertices>{b_v}'
        f'</vertices><triangles>{b_t}</triangles></mesh></object>',
        '<item objectid="1"/><item objectid="2"/>')})
    mesh = mf.load_mesh(path)
    assert mesh.size == pytest.approx((30, 10, 10))
    assert mf.measure(path).parts == 2


def test_a_3mf_that_prints_nothing_is_refused(tmp_path):
    path = write(tmp_path / "empty.3mf", {"3D/3dmodel.model": model("", "")})
    for read in (mf.read_3mf, mf.load_mesh):
        with pytest.raises(ValueError, match="prints no objects"):
            read(path)


def test_the_merged_mesh_keeps_each_object_where_it_was(tmp_path):
    a = mf.Mesh(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]))
    b = a.moved([5, 0, 0])
    merged = mf.merge_meshes([a, b])
    assert len(merged.vertices) == 6 and merged.triangles.max() == 5
    assert merged.size == pytest.approx((6, 1, 0))
