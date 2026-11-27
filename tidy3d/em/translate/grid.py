"""Forward grid queries to core, the way geometry queries are.

``at_core`` is ``core_forwarder`` with the grid's errors: the core's warnings and log lines reach
the Tidy3D log, and its errors are raised as the Tidy3D errors of the same name and message.
``core_arguments`` translates a query's model arguments to core and its core results back, and
``core_schema`` is the translated core model a grid model or simulation keeps.
"""

from __future__ import annotations

import inspect
from functools import cache, wraps
from operator import is_
from typing import TYPE_CHECKING, Any, TypeVar

from flexcompute.geometry.base import core_forwarder
from pydantic import BaseModel

from tidy3d import exceptions
from tidy3d.em.translate.components import from_component, from_schema, translated_schema
from tidy3d.em.translate.core_log import relay_core_log
from tidy3d.em.translate.map import COMPONENT_SCOPES, resolve
from tidy3d.log import log

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_Result = TypeVar("_Result")


def _quietly(build: Callable[[str], Exception]) -> Callable[[str], Exception]:
    """Build the Tidy3D error without logging it: the core logged the message already."""

    def quiet(message: str) -> Exception:
        with log.suppress_output():
            return build(message)

    return quiet


@cache
def _forward() -> Callable[[Callable[..., _Result]], Callable[..., _Result]]:
    """``core_forwarder`` with the grid's errors. Built on the first query, so that
    ``import tidy3d`` does not load the mirror schema."""
    from flexcompute.em.schema.tidy3d import exceptions as core_exceptions

    # Each core error before the error it extends, since the first match builds the Tidy3D
    # error. Core's ``_GeneratedGridSizeError`` is a ``SetupError``, so it is raised as one.
    errors = {
        core_exceptions.SetupError: _quietly(exceptions.SetupError),
        core_exceptions.ValidationError: _quietly(exceptions.ValidationError),
        core_exceptions.DataError: _quietly(exceptions.DataError),
        core_exceptions.Tidy3dImportError: _quietly(exceptions.Tidy3dImportError),
        core_exceptions.Tidy3dError: _quietly(exceptions.Tidy3dError),
    }
    return core_forwarder(log.warning, errors)


core_schema = property(
    translated_schema,
    doc="The translated core schema of the model, cached while the model cannot change.",
)
"""The translated core schema of a grid model or simulation, set on a class as ``_core_schema``.

It is built once through ``translated_schema()``, which calls ``from_component``, and cached
like a geometry's ``_core``. A copy with updates drops it. A model that can change in place
translates on each read.

It is called ``_core_schema``, not ``_core``. ``Simulation`` (through ``AbstractSimulation(Box)``)
and ``LayerRefinementSpec(Box)`` are Box geometries. Their ``_core`` is the ``BoxCore`` that the
inherited geometry forwarders use.

The two hold different objects. ``_core`` is a ``*Core`` wrapper over a geometry record.
``_core_schema`` is the translated schema model. A simulation has both.
"""


def core_class_of(cls: type) -> type:
    """The core schema class ``map.py`` registers for the client class ``cls``, for static
    queries that need no instance."""
    return resolve(COMPONENT_SCOPES[f"{cls.__module__}:{cls.__name__}"].schema)


def core_box(box: Any) -> Any:
    """Core's box with the bounds of the client ``box``, as plain values, for core queries that
    take a box: a box is a geometry, so ``map.py`` registers no schema for it."""
    from flexcompute.geometry.base import BoxCore

    from tidy3d.components.autograd.utils import get_static

    return BoxCore.from_bounds(*get_static(box.bounds))


def core_snapping() -> ModuleType:
    """Core's snapping module, loaded on the first query so that ``import tidy3d`` stays light."""
    from flexcompute.em.schema.tidy3d.components.grid import snapping

    return snapping


def at_core(query: Callable[..., _Result]) -> Callable[..., _Result]:
    """Decorator for a client method that forwards to core's grid code: ``core_forwarder`` with
    the grid's errors, and the core log relayed to the Tidy3D log."""

    @wraps(query)
    def run(*args: Any, **kwargs: Any) -> _Result:
        with relay_core_log():
            return _forward()(query)(*args, **kwargs)

    return run


def _convert(value: Any, model: Callable[[BaseModel], Any]) -> Any:
    """``value`` with each model converted by ``model``, through lists, tuples and dicts.

    A container whose items all stay the same objects passes as is, so a query that fills a
    caller's list or dict in place still does.
    """
    if isinstance(value, BaseModel):
        return model(value)
    if type(value) in (list, tuple):
        items = [_convert(item, model) for item in value]
        return value if all(map(is_, items, value)) else type(value)(items)
    if type(value) is dict:
        items = {key: _convert(item, model) for key, item in value.items()}
        return value if all(items[key] is value[key] for key in value) else items
    return value


def core_arguments(query: Callable[..., _Result]) -> Callable[..., _Result]:
    """Decorator that translates a query's model arguments to core and its core results back.

    The method's own ``self`` or ``cls`` is passed as is, for its body to read its
    ``_core_schema``. The other arguments are translated together: each model through
    ``from_component``, and models that share one client medium get one core medium, translated
    once, so core's per-medium caches still apply within the call. A model that does not translate raises
    ``TypeError``. Core models in the result come back as the client model an argument was
    translated from, or as a new model of their registered client class.
    """
    first = next(iter(inspect.signature(query).parameters), None)
    keep = 1 if first in ("self", "cls") else 0

    @wraps(query)
    def run(*args: Any, **kwargs: Any) -> _Result:
        sources: dict[int, BaseModel] = {}
        media: dict[int, BaseModel] = {}

        def to_schema(model: BaseModel) -> Any:
            medium = getattr(model, "medium", None)
            shared = media.get(id(medium)) if isinstance(medium, BaseModel) else None
            if shared is None:
                schema = from_component(model)
            else:
                # The medium translated already: translate the rest with a plain medium in its
                # place, then validate with the shared core medium.
                schema = from_component(model.model_copy(update={"medium": _plain_medium()}))
            if schema is None:
                raise TypeError(f"'{type(model).__name__}' has no core model to forward.")
            if shared is not None:
                schema = _with_medium(schema, shared)
            elif isinstance(medium, BaseModel):
                media[id(medium)] = schema.medium
            sources[id(schema)] = model
            return schema

        def back(model: BaseModel) -> Any:
            return sources[id(model)] if id(model) in sources else from_schema(model)

        args = (*args[:keep], *(_convert(arg, to_schema) for arg in args[keep:]))
        kwargs = {name: _convert(arg, to_schema) for name, arg in kwargs.items()}
        return _convert(query(*args, **kwargs), back)

    return run


@cache
def _plain_medium() -> BaseModel:
    """A vacuum medium, translated in place of a medium the call translated already."""
    from tidy3d.components.medium import Medium

    return Medium()


def _with_medium(schema: BaseModel, medium: BaseModel) -> BaseModel:
    """``schema`` validated again with ``medium``, quietly: its other values passed already."""
    from flexcompute.core.log import log as core_log

    with core_log.suppress_output():
        return type(schema).model_validate({**dict(schema), "medium": medium})
