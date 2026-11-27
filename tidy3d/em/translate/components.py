"""Registered public-component translation, validation and presentation."""

from __future__ import annotations

from contextlib import nullcontext
from contextvars import ContextVar
from functools import cache
from operator import is_
from typing import TYPE_CHECKING, Any, Protocol, cast

import numpy as np
import xarray as xr
from flexcompute.core.validation import prefix_paths
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError
from pydantic_core import InitErrorDetails

from tidy3d.em.translate.base import apply_translators
from tidy3d.em.translate.core_log import relay_core_log
from tidy3d.em.translate.map import (
    COMPONENT_ERROR_TYPES,
    COMPONENT_SCOPES,
    COMPONENT_WARNINGS_CONSOLIDATED,
    COMPONENT_WARNINGS_LOGGED_ONCE,
    INHERITED_SCOPES,
    resolve,
)
from tidy3d.log import log

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from flexcompute.core.validation import ValidationDiagnostic, ValidationPath

    from tidy3d.components.base import Tidy3dBaseModel


class _KeepsCore(Protocol):
    """A model whose inherited scope checks the core it keeps."""

    @property
    def _core(self) -> object: ...


def _key(cls: type) -> str:
    return f"{cls.__module__}:{cls.__name__}"


def _translating_class(cls: type) -> type | None:
    """Return the class whose registration translates ``cls``; ``None`` opts out.

    A Tidy3D class translates only through its own registration, so a family member
    that misses one fails instead of opting out. A subclass defined outside Tidy3D
    translates through its nearest ancestor with a schema, and opts out when only
    abstract roots without a schema are registered above it.
    """
    if COMPONENT_SCOPES.get(_key(cls)) is not None:
        return cls
    family = [base for base in cls.__mro__ if _key(base) in COMPONENT_SCOPES]
    if not family:
        return None
    owner = next((base for base in family if COMPONENT_SCOPES[_key(base)] is not None), None)
    if cls.__module__.partition(".")[0] != "tidy3d":
        return owner
    raise NotImplementedError(
        f"{cls.__name__} must register its EM schema in tidy3d.em.translate.map."
    )


@cache
def _tidy3d_tag(cls: type) -> str | None:
    """Return the type tag of the nearest Tidy3D class above a class defined outside Tidy3D."""
    if cls.__module__.partition(".")[0] == "tidy3d":
        return None
    from tidy3d.components.types import TYPE_TAG_STR

    return next(
        (
            base.model_fields[TYPE_TAG_STR].default
            for base in cls.__mro__
            if base.__module__.partition(".")[0] == "tidy3d"
            and TYPE_TAG_STR in getattr(base, "model_fields", {})
        ),
        None,
    )


def _retag(value: Any, data: Any) -> None:
    """Give each nested subclass defined outside Tidy3D its Tidy3D ancestor's type tag.

    Pydantic dumps a nested subclass with only the fields of the declared field type, but
    keeps the subclass's own tag, which the schema's literal tags reject.
    """
    if isinstance(value, BaseModel):
        if not isinstance(data, dict):
            return
        tag = _tidy3d_tag(type(value))
        if tag is not None:
            from tidy3d.components.types import TYPE_TAG_STR

            data[TYPE_TAG_STR] = tag
        for name, field in value.__dict__.items():
            if name in data:
                _retag(field, data[name])
    elif isinstance(value, (list, tuple)) and isinstance(data, (list, tuple)):
        for item, item_data in zip(value, data):
            _retag(item, item_data)
    elif isinstance(value, dict) and isinstance(data, dict):
        for key, item in value.items():
            if key in data:
                _retag(item, data[key])


# Error lines the copied schema logs during a translation, per thread and per nested call.
_copied_errors: ContextVar[list[tuple[tuple[Any, ...], dict[str, Any]]] | None] = ContextVar(
    "_copied_errors", default=None
)


def _capture_copied_errors(copied_log: Any) -> None:
    """Route the copied log's ``error`` into ``_copied_errors`` while a translation runs."""
    if "error" in vars(copied_log):
        return
    logged = copied_log.error

    def error(*args: Any, **kwargs: Any) -> None:
        captured = _copied_errors.get()
        if captured is None:
            return logged(*args, **kwargs)
        captured.append((args, kwargs))
        return None

    copied_log.error = error


def from_component(model: BaseModel) -> object | None:
    """Translate registered models; unrelated models opt out, missing family members fail."""
    owner = _translating_class(type(model))
    if owner is None:
        return None
    from flexcompute.core.log import log as copied_log

    from tidy3d.components.autograd.utils import get_static

    data = model.model_dump()
    _retag(model, data)
    # The schema only validates, so a traced value is reduced to its number.
    data = get_static(data)
    if owner is not type(model):
        from tidy3d.components.types import TYPE_TAG_STR

        # A subclass validates as its ancestor, without the fields it adds; the schema
        # fills in the ancestor's type tag.
        data = {
            name: data[name] for name in owner.model_fields.keys() - {TYPE_TAG_STR} if name in data
        }
    # Every model in the data, nested ones included, goes through its class's translator.
    # Field selection drops an outside subclass's type tag, so the walk skips the top level
    # and its registration's translator applies here.
    data = apply_translators(data)
    scope = COMPONENT_SCOPES[_key(owner)]
    if owner is not type(model) and scope.translator is not None:
        data = resolve(scope.translator)(data)
    # The public model already logged its warnings; copies would repeat them past td.log.
    # The copy's error lines are kept and logged only if the translation fails, because then
    # the public model's own check never ran.
    _capture_copied_errors(copied_log)
    errors: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    token = _copied_errors.set(errors)
    try:
        with copied_log.suppress_output():
            return resolve(scope.schema).model_validate(data)
    except PydanticValidationError:
        for args, kwargs in errors:
            log.error(*args, **kwargs)
        raise
    finally:
        _copied_errors.reset(token)


def validate(
    model: BaseModel, *, path: ValidationPath = (), context: object | None = None
) -> tuple[ValidationDiagnostic, ...]:
    """Translate ``model``, run its registered facade and nest the diagnostics under ``path``.

    ``context`` is passed to the facade as ``context=`` only when it is given, so facades
    without a context parameter still work. Unrelated models report nothing. Each call
    translates afresh and keeps no translation.
    """
    owner = _translating_class(type(model))
    if owner is None:
        return ()
    facade = resolve(COMPONENT_SCOPES[_key(owner)].facade)
    schema = from_component(model)
    report = facade(schema) if context is None else facade(schema, context=context)
    return prefix_paths(path, report.diagnostics)


def _value_at(model: BaseModel, path: ValidationPath) -> Any:
    """Return the value at ``path``, or ``None`` when the path does not resolve."""
    value: Any = model
    try:
        for key in path:
            value = value.__dict__[key] if isinstance(value, BaseModel) else value[key]
    except (KeyError, IndexError, TypeError):
        return None
    return value


def _present(
    model: Tidy3dBaseModel,
    diagnostics: Iterable[ValidationDiagnostic],
    *,
    consolidate: bool = False,
) -> None:
    """Log warnings in order, then raise the first error as the public model raised it.

    Only the first error's type is resolved from ``COMPONENT_ERROR_TYPES``. An error with a
    path raises there: a mapped type in Pydantic's ``Value error, `` form with the value at
    the path as its input, otherwise the bare message through the model's location helper.
    An error without a path raises its mapped type, ``ValueError`` by default. A warning whose
    code is in ``COMPONENT_WARNINGS_LOGGED_ONCE`` logs once per session. With ``consolidate``, or
    for a code in ``COMPONENT_WARNINGS_CONSOLIDATED``, consecutive warnings with one code log in
    one ``with log`` block, so the first logs and the rest are counted.
    """
    pending: list[ValidationDiagnostic] = []

    def flush() -> None:
        together = len(pending) > 1 and (
            consolidate or pending[0].code in COMPONENT_WARNINGS_CONSOLIDATED
        )
        with log if together else nullcontext():
            for item in pending:
                log.warning(
                    item.message,
                    custom_loc=list(item.path),
                    log_once=item.code in COMPONENT_WARNINGS_LOGGED_ONCE,
                )
        pending.clear()

    for diagnostic in diagnostics:
        if diagnostic.severity == "warning":
            if pending and pending[-1].code != diagnostic.code:
                flush()
            pending.append(diagnostic)
            continue
        flush()
        type_path = COMPONENT_ERROR_TYPES.get(diagnostic.code)
        error_type = resolve(type_path) if type_path else None
        if not diagnostic.path:
            raise (error_type or ValueError)(diagnostic.message)
        if error_type is None:
            model._raise_validation_error_at_loc(diagnostic.message, *diagnostic.path)
        raise PydanticValidationError.from_exception_data(
            type(model).__name__,
            [
                InitErrorDetails(
                    type="value_error",
                    loc=diagnostic.path,
                    input=_value_at(model, diagnostic.path),
                    ctx={"error": error_type(diagnostic.message)},
                )
            ],
            hide_input=True,
        )
    flush()


def present_with_context(model: Tidy3dBaseModel, validate: Callable[[Any], Any]) -> None:
    """Present what ``validate`` reports on the schema of ``model``, consolidated by code.

    ``validate`` runs only the checks that read a context, such as the ones before an upload or a
    solver run. Construction ran every other check, and its warnings and log lines were shown when
    the model was built, so the core output of this run stays quiet.
    """
    from flexcompute.core.log import log as copied_log

    with copied_log.suppress_output():
        report = validate(from_component(model))
    _present(model, report.diagnostics, consolidate=True)


def _changes_in_place(value: Any) -> bool:
    """Whether ``value`` holds a list, dict or writable array, through tuples and model fields."""
    if isinstance(value, BaseModel):
        return any(_changes_in_place(v) for k, v in value.__dict__.items() if k != "attrs")
    if isinstance(value, tuple):
        return any(map(_changes_in_place, value))
    if isinstance(value, xr.DataArray):
        value = value.data
    return isinstance(value, (list, dict)) or (
        isinstance(value, np.ndarray) and value.flags.writeable
    )


# Holds the field values an instance passed its construction checks with.
_VALIDATED_ON_CONSTRUCTION = "_validated_on_construction"


class _PassedValues(tuple):
    """Field values an instance passed with. A deep copy shares them instead of copying."""

    def __deepcopy__(self, memo: dict) -> _PassedValues:
        return self


# Holds the schema an instance translated to, so its cached grid serves repeated queries.
_TRANSLATED_SCHEMA = "_translated_schema"


def _remember_validated_grid(model: Tidy3dBaseModel, schema: Any) -> None:
    """Seed an immutable FDTD or EME simulation's grid with the one its validation built in core.

    Only the client grid and snapping lines survive construction, not the translated simulation.
    A copy with updated fields clears the cache, so it builds its own. An EME simulation's grid is
    the grid of the FDTD simulation it converts to, which its ``validate_as_fdtd_sim`` rule builds.
    """
    # Other simulation families have different translations and build their own grid.
    key = _key(type(model))
    if key not in (
        "tidy3d.components.simulation.model:Simulation",
        "tidy3d.components.eme.simulation:EMESimulation",
    ):
        return
    fdtd = schema if key.endswith(":Simulation") else schema._cached_properties.get("_as_fdtd_sim")
    built = None if fdtd is None else fdtd.built_grid_and_snapping_lines()
    if built is None or _changes_in_place(model) or model._strip_traced_fields():
        return
    grid, lines = built
    if fdtd is schema:
        model._cached_properties["_grid_and_snapping_lines"] = (from_schema(grid), list(lines))
    else:
        model._cached_properties["grid"] = from_schema(grid)


@cache
def _client_class(schema: type) -> type | None:
    """The client class registered for ``schema`` in ``map.py``, or ``None``.

    The first registration wins. Only entries whose schema path names ``schema`` are imported.
    """
    suffix = f":{schema.__name__}"
    for key, scope in COMPONENT_SCOPES.items():
        if scope is not None and scope.schema.endswith(suffix) and resolve(scope.schema) is schema:
            return resolve(key)
    return None


def from_schema(model: BaseModel) -> BaseModel:
    """The client model of a core model, as the client class registered for its schema class.

    Raises ``TypeError`` for a core model no client class registers, so a core model never
    reaches users.
    """
    client = _client_class(type(model))
    if client is None:
        raise TypeError(f"No client class is registered for core '{type(model).__name__}'.")
    return client.model_validate(model.model_dump())


def translated_schema(model: Tidy3dBaseModel) -> object | None:
    """The schema of ``model``, translated once per instance while the model cannot change."""
    cached = model._cached_properties.get(_TRANSLATED_SCHEMA)
    if cached is not None:
        return cached[0]
    schema = from_component(model)
    if not _changes_in_place(model):
        model._cached_properties[_TRANSLATED_SCHEMA] = _PassedValues((schema,))
    return schema


def validate_on_construction(model: Tidy3dBaseModel) -> Tidy3dBaseModel:
    """Run the model's construction scopes, base first.

    The scopes are each inherited scope in the model's class stack, which checks the core
    the model keeps, then the scope the model translates through, when it is flagged
    ``on_construction``. Each scope's diagnostics are presented before the next scope runs,
    so the first scope that reports an error stops the rest: a scope never checks a model
    whose base failed.

    Other models are left alone, but a missing family registration fails here. Pydantic runs
    this hook again when a parent takes the instance as a field. An instance whose field
    values are the ones it passed with is not checked again. A validated copy or a
    ``model_copy`` with updates starts with an empty cache. An unchanged deep copy shares
    the stored values instead of copying them, so it is checked when a parent takes it
    unless its fields are the same objects. An instance that holds a list, dict or writable
    array anywhere below it, other than in ``attrs``, is
    always checked, since that value can change in place. Data arrays are writable. Array
    fields such as ``ArrayFloat1D`` are read-only, so they do not count.
    """
    owner = _translating_class(type(model))
    translated = owner is not None and COMPONENT_SCOPES[_key(owner)].on_construction
    # An inherited scope sits on a root such as Geometry, above every family, so it runs first.
    inherited = [
        INHERITED_SCOPES[_key(base)]
        for base in reversed(type(model).__mro__)
        if _key(base) in INHERITED_SCOPES
    ]
    if not translated and not inherited:
        return model
    values = tuple(model.__dict__.values())
    passed = model._cached_properties.get(_VALIDATED_ON_CONSTRUCTION)
    if passed is not None and all(map(is_, passed, values)):
        return model
    # The schema logs through the core logger while its rules run, for example the warnings of
    # its grid build, so relay them to the Tidy3D log.
    with relay_core_log():
        for facade in inherited:
            _present(model, resolve(facade)(cast("_KeepsCore", model)._core).diagnostics)
        if translated:
            schema = from_component(model)
            _present(model, resolve(COMPONENT_SCOPES[_key(owner)].facade)(schema).diagnostics)
            _remember_validated_grid(model, schema)
    if not _changes_in_place(model):
        model._cached_properties[_VALIDATED_ON_CONSTRUCTION] = _PassedValues(values)
    return model


def run_model_rules(
    model: Tidy3dBaseModel,
    *rules: Callable[[Any], tuple[ValidationDiagnostic, ...]],
) -> Tidy3dBaseModel:
    """Translate once, run each scope's model-level rules in order, and present them.

    Call it from a public model's after validator with one rule callable per scope, each
    taking the translated schema. Rules run in the order given. The first scope that
    reports an error ends the run. Warnings are logged and the first error is raised as
    ``_present`` raises it.
    """
    schema = from_component(model)
    diagnostics: tuple[ValidationDiagnostic, ...] = ()
    for scope_rules in rules:
        reported = scope_rules(schema)
        diagnostics += reported
        if any(diagnostic.severity == "error" for diagnostic in reported):
            break
    _present(model, diagnostics)
    return model
