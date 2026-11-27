"""Result-data file boundary helpers for public Tidy3D and the migrated EM schema files."""

from __future__ import annotations

from typing import TYPE_CHECKING

from tidy3d.em.translate import data_from_tidy3d, data_to_tidy3d
from tidy3d.em.translate.file.task import from_em_schema_file, to_em_schema_file

if TYPE_CHECKING:
    from collections.abc import Mapping
    from os import PathLike


__all__ = [
    "from_em_schema_file",
    "from_tidy3d_file",
    "to_em_schema_file",
    "to_tidy3d_file",
    "to_tidy3d_file_from_em_schema_file",
]


def from_tidy3d_file(path: str | PathLike[str]) -> object:
    """Load a public Tidy3D result-data file and convert it to schema data."""

    from tidy3d import Tidy3dBaseModel

    return data_from_tidy3d(Tidy3dBaseModel.from_file(path))


def to_tidy3d_file(
    schema_data: object,
    path: str | PathLike[str],
    *,
    submitted: Mapping[str, object] | None = None,
) -> str | PathLike[str]:
    """Convert schema result data and write a public Tidy3D result-data file.

    ``submitted`` is passed to :func:`data_to_tidy3d`.
    """

    data_to_tidy3d(schema_data, submitted=submitted).to_file(path)
    return path


def to_tidy3d_file_from_em_schema_file(
    schema_path: str | PathLike[str],
    path: str | PathLike[str],
    *,
    submitted: Mapping[str, object] | None = None,
) -> str | PathLike[str]:
    """Convert a schema result-data file and write a public Tidy3D result-data file."""

    schema_data = from_em_schema_file(schema_path)
    return to_tidy3d_file(schema_data, path, submitted=submitted)
