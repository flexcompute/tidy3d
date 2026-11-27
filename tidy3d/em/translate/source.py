"""Translators for source classes whose schema needs data only public Tidy3D can compute."""

from __future__ import annotations

from typing import Any


def fill_broadband_pulse(payload: dict[str, Any]) -> dict[str, Any]:
    """Fill the schema-only fields from the ``tidy3d-extras`` pulse: the facts the schema rules
    read, which the schema cannot compute without the extension.

    A missing extension stops the translation before any other check, then a ``freq_range``
    the source rule rejects stops it with the rule's error at the field.
    """

    from flexcompute.em.source.schema.time import CHEB_GRID_WIDTH, DEFAULT_SIGMA
    from flexcompute.em.source.validation import validate_broadband_freq_range

    from tidy3d.components.source.time import BroadbandPulse
    from tidy3d.em.translate.components import _present
    from tidy3d.packaging import check_tidy3d_extras_licensed_feature

    check_tidy3d_extras_licensed_feature("BroadbandPulse")
    # model_construct: validating would run this translation again on the construction path.
    pulse = BroadbandPulse.model_construct(**payload)
    # The extension cannot build a pulse from a range the source rule rejects.
    _present(pulse, validate_broadband_freq_range(pulse.freq_range))
    # From the pulse as given, so the schema's grid, run time and checks match bit for bit.
    return {
        **payload,
        "pulse_freq0": pulse._freq0,
        "pulse_end_time": pulse.end_time(),
        "pulse_frequency_range_sigma_4": pulse.frequency_range_sigma(DEFAULT_SIGMA),
        "pulse_frequency_range_sigma_1_5": pulse.frequency_range_sigma(CHEB_GRID_WIDTH),
    }
