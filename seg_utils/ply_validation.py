"""Early validation for Gaussian Splatting PLY inputs."""

from __future__ import annotations

from dataclasses import dataclass
from math import isqrt
from pathlib import Path


_SUPPORTED_FORMATS = {
    "ascii",
    "binary_little_endian",
    "binary_big_endian",
}
_SUPPORTED_SCALAR_TYPES = {
    "char",
    "uchar",
    "short",
    "ushort",
    "int",
    "uint",
    "float",
    "double",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "float32",
    "float64",
}
_MAX_HEADER_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class GaussianPlyMetadata:
    """Validated structural metadata required by GaussianModel.load_ply."""

    vertex_count: int
    sh_degree: int
    ply_format: str
    vertex_properties: tuple[str, ...]


def _indexed_properties(properties: set[str], prefix: str) -> list[str]:
    indexed = []
    for name in properties:
        if not name.startswith(prefix):
            continue
        suffix = name[len(prefix) :]
        if not suffix.isdigit():
            raise ValueError(f"Invalid indexed 3DGS property name: {name}")
        indexed.append((int(suffix), name))
    indexed.sort()
    if [index for index, _ in indexed] != list(range(len(indexed))):
        raise ValueError(f"3DGS PLY {prefix} properties must be contiguous from 0")
    return [name for _, name in indexed]


def inspect_3dgs_ply(ply_path: str | Path) -> GaussianPlyMetadata:
    """Validate the PLY header expected by the vendored GaussianModel loader."""
    path = Path(ply_path)
    vertex_count = None
    ply_format = None
    current_element = None
    first_element = None
    vertex_properties: list[str] = []
    header_bytes = 0
    found_header_end = False

    with path.open("rb") as ply_file:
        first_line = ply_file.readline()
        header_bytes += len(first_line)
        if first_line.strip() != b"ply":
            raise ValueError(f"Not a PLY file: {path}")

        while header_bytes <= _MAX_HEADER_BYTES:
            raw_line = ply_file.readline()
            if not raw_line:
                break
            header_bytes += len(raw_line)
            try:
                line = raw_line.decode("ascii").strip()
            except UnicodeDecodeError as error:
                raise ValueError(f"PLY header is not ASCII: {path}") from error
            if not line or line.startswith("comment") or line.startswith("obj_info"):
                continue
            parts = line.split()
            keyword = parts[0]
            if keyword == "end_header":
                found_header_end = True
                break
            if keyword == "format":
                if (
                    len(parts) != 3
                    or parts[1] not in _SUPPORTED_FORMATS
                    or parts[2] != "1.0"
                ):
                    raise ValueError(f"Unsupported or invalid PLY format line: {line}")
                ply_format = parts[1]
            elif keyword == "element":
                if len(parts) != 3:
                    raise ValueError(f"Invalid PLY element line: {line}")
                current_element = parts[1]
                if first_element is None:
                    first_element = current_element
                try:
                    count = int(parts[2])
                except ValueError as error:
                    raise ValueError(f"Invalid PLY element count: {line}") from error
                if count < 0:
                    raise ValueError(f"PLY element count cannot be negative: {line}")
                if current_element == "vertex":
                    if vertex_count is not None:
                        raise ValueError("PLY contains multiple vertex elements")
                    vertex_count = count
            elif keyword == "property" and current_element == "vertex":
                if len(parts) != 3 or parts[1] not in _SUPPORTED_SCALAR_TYPES:
                    raise ValueError(
                        "3DGS vertex properties must be scalar PLY properties"
                    )
                property_name = parts[2]
                if property_name in vertex_properties:
                    raise ValueError(
                        f"PLY contains duplicate vertex property: {property_name}"
                    )
                vertex_properties.append(property_name)

    if header_bytes > _MAX_HEADER_BYTES:
        raise ValueError("PLY header exceeds the 16 MiB safety limit")
    if not found_header_end:
        raise ValueError(f"PLY header has no end_header marker: {path}")
    if ply_format is None:
        raise ValueError("PLY header has no format declaration")
    if first_element != "vertex":
        raise ValueError(
            "3DGS PLY must place the vertex element first because the loader "
            "reads plydata.elements[0]"
        )
    if vertex_count is None:
        raise ValueError("PLY header has no vertex element")
    if vertex_count == 0:
        raise ValueError("3DGS PLY contains no Gaussian vertices")

    properties = set(vertex_properties)
    required = {
        "x",
        "y",
        "z",
        "f_dc_0",
        "f_dc_1",
        "f_dc_2",
        "opacity",
        "scale_0",
        "scale_1",
        "scale_2",
        "rot_0",
        "rot_1",
        "rot_2",
        "rot_3",
    }
    missing = sorted(required - properties)
    if missing:
        raise ValueError(
            "PLY is not a compatible 3D Gaussian Splatting model; missing "
            f"vertex properties: {', '.join(missing)}"
        )

    dc_names = _indexed_properties(properties, "f_dc_")
    rest_names = _indexed_properties(properties, "f_rest_")
    scale_names = _indexed_properties(properties, "scale_")
    rotation_names = _indexed_properties(properties, "rot_")
    if len(dc_names) != 3:
        raise ValueError("3DGS PLY must contain exactly 3 f_dc properties")
    if len(scale_names) != 3:
        raise ValueError("3DGS PLY must contain exactly 3 scale properties")
    if len(rotation_names) != 4:
        raise ValueError("3DGS PLY must contain exactly 4 rotation properties")
    if len(rest_names) % 3 != 0:
        raise ValueError("3DGS PLY f_rest property count must be divisible by 3")

    coefficient_count = len(rest_names) // 3 + 1
    coefficient_root = isqrt(coefficient_count)
    if coefficient_root**2 != coefficient_count:
        raise ValueError("3DGS PLY spherical-harmonics property count is invalid")
    return GaussianPlyMetadata(
        vertex_count=vertex_count,
        sh_degree=coefficient_root - 1,
        ply_format=ply_format,
        vertex_properties=tuple(vertex_properties),
    )
