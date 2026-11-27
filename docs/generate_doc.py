# Generate documentation for Material Library (Python)
from __future__ import annotations

import io

import numpy as np

from tidy3d import charge_material_library as charge_lib
from tidy3d import material_library as lib
from tidy3d.components.material.multi_physics import MultiPhysicsMedium
from tidy3d.components.material.tcad.charge import (
    AnisotropicPermittivity,
    ChargeConductorMedium,
    ChargeInsulatorMedium,
    SemiconductorMedium,
)
from tidy3d.components.tcad.generation_recombination import (
    HurkxDirectBandToBandTunneling,
    SelberherrImpactIonization,
    ShockleyReedHallRecombination,
)
from tidy3d.components.tcad.mobility import (
    CanaliFieldDependence,
    TransferredElectronFieldDependence,
)
from tidy3d.constants import C_0, K_B
from tidy3d.material_library.material_library import (
    MaterialItem,
    MaterialItem2D,
    MaterialItemUniaxial,
    csi_default_migration_message,
)

LOW_LOSS_THRESHOLD = 2e-5

MATERIAL_LIBRARY_NOTES = {
    "cSi": (
        f".. note::\n\n   {csi_default_migration_message(rst=True)}\n\n"
        ".. note::\n\n"
        "   The charge part of ``'Si_MultiPhysics'`` has a constant band gap and constant "
        "densities of states. For charge simulations, use ``charge_material_library['cSi']`` "
        "from the `charge material library <charge_material_library.html>`_, which cites the "
        "sources of its parameters and also holds other semiconductors, insulators and "
        "metals.\n\n"
    ),
    "Au": (
        ".. note::\n\n"
        "   For infrared-only simulations, the ``'Olmon2012evaporated_IR'`` variant keeps the previous "
        "3-pole coefficients over 3.5 - 24.93 :math:`{\\mu}m`, where they match the reference data "
        "as accurately as the default; fewer poles means lower simulation cost.\n\n"
    ),
    "Ag": (
        ".. note::\n\n"
        "   For infrared-only simulations, the ``'Rakic1998BB_IR'`` variant keeps the previous "
        "3-pole coefficients over 1.4 - 12.4 :math:`{\\mu}m`, where they match the reference data "
        "as accurately as the default; fewer poles means lower simulation cost.\n\n"
    ),
    "Cr": (
        ".. note::\n\n"
        "   For infrared-only simulations, the ``'Rakic1998BB_IR'`` variant keeps the previous "
        "3-pole coefficients over 3.2 - 62 :math:`{\\mu}m`, where they match the reference data "
        "as accurately as the default; fewer poles means lower simulation cost.\n\n"
    ),
    "Be": (
        ".. note::\n\n"
        "   For infrared-only simulations, the ``'Rakic1998BB_IR'`` variant keeps the previous "
        "4-pole coefficients over 1 - 62 :math:`{\\mu}m`, where they match the reference data "
        "as accurately as the default; fewer poles means lower simulation cost.\n\n"
    ),
}

PREFERRED_VARIANT_ORDER = {
    "SiO2": ("Palik_NoLoss",),
}


def _variant_sort_key(material_abbr: str, variant_item: tuple[str, object]) -> tuple[int, int, str]:
    """Sort variants alphabetically, with selected recommended variants first."""
    variant_name = variant_item[0]
    preferred_variants = PREFERRED_VARIANT_ORDER.get(material_abbr, ())
    if variant_name in preferred_variants:
        return (0, preferred_variants.index(variant_name), variant_name.lower())
    return (1, 0, variant_name.lower())


def _variant_name_for_medium(mat: MaterialItem, medium: object) -> str | None:
    """Return the first variant name whose medium matches ``medium``."""
    for variant_name, variant in mat.variants.items():
        if variant.medium == medium:
            return variant_name
    return None


def _write_rst_table(f, columns, name, rows, width):
    """Write a simple RST table, padding each column to its width."""
    tab = "   "
    divider = tab + " ".join("=" * width[col] for col in columns) + "\n"
    f.write(".. table::\n")
    f.write(tab + ":widths: auto\n\n")
    f.write(divider)
    f.write(
        tab + " ".join(name[col] + " " * (width[col] - len(name[col])) for col in columns) + "\n"
    )
    f.write(divider)
    for row in rows:
        f.write(
            tab + " ".join(row[col] + " " * (width[col] - len(row[col])) for col in columns) + "\n"
        )
    f.write(divider)
    f.write("\n")


def _write_references(f, ref_list):
    """Write the numbered reference list of one material."""
    ref_string = ""
    for ref in ref_list:
        if ref.journal is not None:
            ref_string += "#. \\" + ref.journal
        for link in ["doi", "url"]:
            value = getattr(ref, link)
            if value is not None:
                ref_string += " `[" + link + "] <" + value + ">`__"
        ref_string += "\n"
    if ref_string:
        f.write("References:\n\n")
        f.write(ref_string)
        f.write("\n")


def generate_material_library_doc():
    # Display unit for "Valid range" in table, select from 'eV', 'um', 'THz'
    unit = "um"

    # doc file path
    fname = "./api/material_library.rst"

    def num2str(num):
        if np.isinf(num):
            return " "
        return str(round(num, 2))

    with open(fname, "w") as f:
        # Write file header
        header = (
            "****************\n"
            "Material Library\n"
            "****************\n\n"
            ".. currentmodule:: tidy3d\n\n"
            "The material library is a dictionary containing various dispersive models from real world materials. To use the materials in the library, import it first by:\n\n"
            ">>> from tidy3d import material_library\n\n"
            "The key of the dictionary is the abbreviated material name.\n\n"
            'Note: some materials have multiple variant models, in which case the second key is the "variant" name.\n\n'
            'To import a material "mat" of variant "var":\n\n'
            ">>> medium = material_library['mat']['var']\n\n"
            "For example, silver measured by A. D. Rakic et al. (1998) can be loaded as:\n\n"
            ">>> silver = material_library['Ag']['Rakic1998BB']\n\n"
            "You can also import the default variant of a material by:\n\n"
            ">>> medium = material_library['mat'].medium\n\n"
            "It is often useful to see the full list of variants for a given medium:\n\n"
            ">>> print(material_library['mat'].variants.keys())\n\n"
            "To access the details of a variant, including material model, references and tabulated data, use the following command:\n\n"
            ">>> material_library['mat'].variants['var']\n\n\n"
        )
        f.write(header)

        for abbr, mat in sorted(
            lib.items(), key=lambda item: item[0].lower()
        ):  # iterate materials sorted by material abbreviation
            if isinstance(mat, type):
                # Write material title
                title = mat.__name__ + ' ("' + abbr + '")'
                f.write(title + "\n")
                f.write("=" * len(title) + "\n\n")
                f.write(".. autosummary::\n")
                f.write("   :toctree: _autosummary/\n\n")
                f.write("   " + mat.__name__ + "\n\n")

            else:
                # Write material title
                title = mat.name + ' ("' + abbr + '")'
                f.write(title + "\n")
                f.write("=" * len(title) + "\n\n")

                # Place holders
                ref_list = []  # references
                code_string = ""  # example code

                # Initialize table
                columns = ["variant", "range", "model", "ref"]  # column key
                name = {  # column label
                    "variant": "Variant",
                    "range": "Valid for",
                    "model": "Model Info",
                    "ref": "Reference",
                }
                rows = []  # rows of contents
                width = {}  # column width
                for col in columns:
                    width[col] = len(name[col]) + 2

                for varname, var in sorted(
                    mat.variants.items(), key=lambda item: _variant_sort_key(abbr, item)
                ):
                    # Initialize row
                    row = {}

                    # Variant name
                    row["variant"] = "``'" + varname + "'``"
                    if varname == mat.default:
                        row["variant"] += " (default)"

                    # Load medium
                    medium = var.medium

                    # for uniaxial medium, use optical_axis=0 and xx component as representative
                    if isinstance(mat, MaterialItemUniaxial):
                        medium = medium(0).xx

                    if isinstance(mat, MaterialItem2D):
                        row["model"] = ":class:`Medium2D`"
                    elif isinstance(mat, MaterialItemUniaxial):
                        row["model"] = ":class:`AnisotropicMedium`"
                    elif isinstance(medium, MultiPhysicsMedium):
                        row["model"] = ":class:`MultiPhysicsMedium`"
                        optical_variant = _variant_name_for_medium(mat, medium.optical)
                        if optical_variant is not None:
                            row["model"] += f" (optical: ``'{optical_variant}'``)"
                    elif isinstance(mat, MaterialItem):
                        # Pole number
                        row["model"] = str(len(medium.poles)) + "-pole"
                        # Lossy (based on model)
                        nonzero = np.sum(np.abs(np.array(medium.poles).real))
                        if nonzero:
                            if medium.loss_upper_bound < LOW_LOSS_THRESHOLD:
                                row["model"] += ", low loss"
                            else:
                                row["model"] += ", lossy"
                        else:
                            row["model"] += ", lossless"

                    else:
                        row["model"] = ""

                    # Valid range
                    if medium.frequency_range is None:
                        row["range"] = "Not specified"
                    else:
                        freq = np.array(medium.frequency_range) / 1e12  # THz
                        if freq[0] == 0:
                            wl = np.array([np.inf, C_0 / (freq[1] * 1e12)])  # um
                        else:
                            wl = C_0 / (freq * 1e12)  # um
                        ev = 1.2398 / wl  # eV
                        unit_disp = unit
                        if unit == "um":
                            rng = wl
                            # unit_disp = '$\mu$m' # for .md file
                            unit_disp = r":math:`{\mu}m`"
                        elif unit == "THz":
                            rng = freq
                        elif unit == "eV":
                            rng = ev
                        row["range"] = (
                            num2str(min(rng)) + " - " + num2str(max(rng)) + " " + unit_disp
                        )

                    # Reference
                    if var.reference is not None:
                        row["ref"] = ""
                        for ref in var.reference:
                            if ref in ref_list:
                                row["ref"] += "[" + num2str(ref_list.index(ref) + 1) + "]"
                            else:
                                row["ref"] += "[" + num2str(len(ref_list) + 1) + "]"
                                ref_list.append(ref)

                    # Data
                    if var.data_url is not None:
                        row["ref"] += " `[data] <" + var.data_url + ">`__"

                    # Update table contents
                    rows.append(row)

                    # Update table column width
                    for col in columns:
                        if width[col] < len(row[col]):
                            width[col] = len(row[col])

                    # Update example code
                    if isinstance(mat, MaterialItemUniaxial):
                        code_string += (
                            ">>> medium = material_library['"
                            + abbr
                            + "']['"
                            + varname
                            + "'](optical axis)"
                            + " # 'optical axis' can take value 0/1/2 for x/y/z axis.\n\n"
                        )
                    else:
                        code_string += (
                            ">>> medium = material_library['" + abbr + "']['" + varname + "']\n\n"
                        )

                _write_rst_table(f, columns, name, rows, width)

                if abbr in MATERIAL_LIBRARY_NOTES:
                    f.write(MATERIAL_LIBRARY_NOTES[abbr])

                # Write code example
                if len(code_string) != 0:
                    f.write("Examples:\n\n")
                    f.write(code_string)

                _write_references(f, ref_list)


CHARGE_LIBRARY_HEADER = (
    "***********************\n"
    "Charge Material Library\n"
    "***********************\n\n"
    ".. currentmodule:: tidy3d\n\n"
    "The charge material library holds semiconductor, insulator and metal media for "
    "charge and conduction simulations. It is indexed like the optical "
    "`material library <material_library.html>`_:\n\n"
    ">>> from tidy3d import charge_material_library\n\n"
    ">>> silicon = charge_material_library['cSi'].medium\n\n"
    ">>> germanium = charge_material_library['Ge']['HighField']\n\n"
    ">>> print(charge_material_library['cSi'].variants.keys())\n\n"
    "An entry is a charge medium only. Combine it with an optical model when a "
    "simulation needs both:\n\n"
    ">>> import tidy3d as td\n"
    ">>> silicon = td.MultiPhysicsMedium(\n"
    "...     optical=td.material_library['cSi']['Palik_LowLoss'],\n"
    "...     charge=td.charge_material_library['cSi'].medium,\n"
    "... )\n\n"
    "Add doping with ``updated_copy``. A doped copy keeps the name of the library "
    "medium, and :class:`MediumMediumInterface` finds media by name, so give each "
    "doped region its own name:\n\n"
    ">>> import tidy3d as td\n"
    ">>> silicon = td.charge_material_library['cSi'].medium\n"
    ">>> p_silicon = silicon.updated_copy(\n"
    "...     name='Si_p', N_a=[td.ConstantDoping(concentration=1e17)]\n"
    "... )\n"
    ">>> n_silicon = silicon.updated_copy(\n"
    "...     name='Si_n', N_d=[td.ConstantDoping(concentration=1e17)]\n"
    "... )\n\n"
    "What the entries contain\n"
    "========================\n\n"
    "Each material lists the references its values are taken from or fitted to. Values "
    "describe bulk crystal unless this page says "
    "otherwise. Real device layers can differ: carrier lifetimes change by orders of "
    "magnitude with growth and processing, and thin-film mobilities, strained band gaps "
    "and the work functions of deposited contacts differ from bulk values. Calibrate "
    "these parameters against measurements of your own devices.\n\n"
    "Each semiconductor has two variants. ``'LowField'``, the default, has doping- and "
    "temperature-dependent mobility, Shockley-Read-Hall, radiative and Auger "
    "recombination, a temperature-dependent band gap and the electron affinity. "
    "``'HighField'`` adds a high-field mobility for both carriers, impact ionization "
    "and trap-assisted tunneling. Only silicon has band-gap narrowing, and only "
    "silicon's ``'HighField'`` variant has band-to-band tunneling. Add either to "
    "another semiconductor with ``updated_copy``.\n\n"
    "In ``'HighField'``, electrons in gallium arsenide and indium phosphide follow the "
    "transferred-electron law, whose drift velocity peaks and then falls. All other carriers "
    "saturate. Both laws are driven by the electric field, the default ``driving_force``. For gallium arsenide or indium phosphide "
    "devices with an n+/n or p+/p step, see the note of "
    ":class:`TransferredElectronFieldDependence`.\n\n"
    "``'LowField'`` has no velocity saturation, which sets in near 8 kV/cm for "
    "electrons in silicon, 1.5 kV/cm in germanium, 4 kV/cm in gallium arsenide and "
    "10 kV/cm in indium phosphide. It also has no impact ionization or tunneling, which "
    "set in above about 100 kV/cm. Use ``'HighField'`` when current flows through such "
    "fields. Below them, its extra models only add solve time.\n\n"
    "Semiconductor media are named after the material and the variant, such as "
    "``'cSi_LowField'`` and ``'cSi_HighField'``, so both variants can be used in one "
    "simulation. Insulators, metals and polysilicon have one variant, keyed by its main "
    "reference, and their media are named after the material key, such as ``'SiO2'`` "
    "or ``'Al'``.\n\n"
    "Richardson constants are left unset. At a heterojunction, the accelerated solver derives "
    "them from the density-of-states mass of each medium. A Schottky contact, set with "
    "``model='schottky_mott'`` and available only on the accelerated solver, needs "
    "``richardson_electron`` and ``richardson_hole`` on the semiconductor it touches. "
    "Set them with ``updated_copy`` first.\n\n"
    "``'SiO2'``, ``'Si3N4'``, ``'Al2O3'``, ``'HfO2'``, ``'TiN'`` and the polysilicon "
    "entries describe grown or deposited films. ``'Al2O3'`` is atomic-layer-deposited "
    "alumina, and ``'Sapphire'`` is the crystal. The elemental metals have the "
    "conductivity of annealed bulk metal at 300 K, except titanium, whose value is at "
    "273 K.\n\n"
    "Alloys are not included. :class:`AlloyMobility` interpolates the mobility between "
    "two :class:`CaugheyThomasMobility` end members. The band gap, densities of states "
    "and electron affinity of the alloy have to be set separately.\n\n"
    ".. note::\n\n"
    "   The legacy solver, selected with ``use_accelerated_solver=False``, runs none of "
    "the semiconductors on this page and rejects ``'Sapphire'``. See "
    ":ref:`charge-accelerated-only-features`.\n\n\n"
)

CHARGE_LIBRARY_NOTES = {
    "cSi": (
        ".. note::\n\n"
        "   ``material_library['cSi']['Si_MultiPhysics']`` carries a different silicon "
        "charge model. Its constant 1.11 eV band gap and constant densities of states give "
        "an intrinsic density of :math:`1.41 \\times 10^{10}` cm :sup:`-3` at 300 K. "
        "``charge_material_library['cSi']`` gives :math:`9.60 \\times 10^{9}` cm :sup:`-3`, "
        "close to the :math:`9.65 \\times 10^{9}` cm :sup:`-3` that Altermatt et al. "
        "recommend.\n\n"
    ),
    "Ge": (
        ".. note::\n\n"
        "   The Shockley-Read-Hall lifetimes, 1 ns for both carriers, are those of "
        "epitaxial germanium on silicon, where the defective interface limits them to the "
        "0.4 to 2.6 ns measured in such films. They grow with film thickness. Bulk "
        "germanium of high purity reaches about 1 ms, so raise ``tau_n`` and ``tau_p`` "
        "to model bulk material. The band gap is that of unstrained germanium. Germanium "
        "grown on silicon is under a small tensile strain that narrows its band gap.\n\n"
    ),
    "GaAs": (
        ".. note::\n\n"
        "   The Shockley-Read-Hall lifetimes are 3 :math:`{\\mu}s` for holes and 5.7 ns for "
        "electrons. With a hole lifetime this long, radiative recombination sets the hole "
        "lifetime in n-type layers. The electron lifetime is the trap-limited value measured "
        "in p-type layers.\n\n"
    ),
    "InP": (
        ".. note::\n\n"
        "   The Shockley-Read-Hall lifetimes are those of pure material, 3 :math:`{\\mu}s` "
        "for holes and 2 ns for electrons. With these, radiative recombination sets the hole "
        "lifetime in n-type layers. Doped n-type indium phosphide recombines through traps "
        "faster, so lower ``tau_p`` to model it.\n\n"
    ),
    "Sapphire": (
        ".. note::\n\n"
        "   Sapphire is uniaxial, with its c axis along z. For a substrate cut other than "
        "c-plane, set the ``rotation`` of its :class:`AnisotropicPermittivity`. Conduction "
        "simulations accept only a scalar permittivity, so they reject this entry.\n\n"
    ),
    "Ti": (
        ".. note::\n\n   The conductivity is the 273 K value, the only one the handbook lists.\n\n"
    ),
}


def _charge_permittivity(medium):
    """The static permittivity of a charge medium, scalar or principal values."""
    permittivity = medium.permittivity
    if isinstance(permittivity, AnisotropicPermittivity):
        return f"({permittivity.xx}, {permittivity.yy}, {permittivity.zz})"
    return f"{permittivity}"


MOBILITY_MODEL_NAMES = {"CaugheyThomas": "Caughey-Thomas"}


def _charge_field_models(medium):
    """The high-field models a semiconductor medium carries."""
    models = []
    if isinstance(medium.mobility_n.field_dependence, TransferredElectronFieldDependence):
        models.append("transferred-electron velocity")
    if any(
        isinstance(mobility.field_dependence, CanaliFieldDependence)
        for mobility in (medium.mobility_n, medium.mobility_p)
    ):
        models.append("velocity saturation")
    if any(isinstance(model, SelberherrImpactIonization) for model in medium.R):
        models.append("impact ionization")
    if any(
        isinstance(model, ShockleyReedHallRecombination) and model.field_enhancement is not None
        for model in medium.R
    ):
        models.append("trap-assisted tunneling")
    if any(isinstance(model, HurkxDirectBandToBandTunneling) for model in medium.R):
        models.append("band-to-band tunneling")
    return models


def _charge_medium_summary(medium):
    """One-line description of the physics a charge medium carries."""
    if isinstance(medium, SemiconductorMedium):
        e_g = medium.E_g.band_gap_energy(300.0)
        n_c = medium.N_c.get_effective_DOS(300.0)
        n_v = medium.N_v.get_effective_DOS(300.0)
        n_i = np.sqrt(n_c * n_v) * np.exp(-e_g / (2 * K_B * 300.0))
        mantissa, exponent = f"{n_i:.2e}".split("e")
        mobility = type(medium.mobility_n).__name__.removesuffix("Mobility")
        summary = (
            f":math:`\\varepsilon_r` = {_charge_permittivity(medium)}, "
            f":math:`E_g` = {e_g:.4g} eV, "
            f":math:`n_i` = :math:`{mantissa} \\times 10^{{{int(exponent)}}}` cm :sup:`-3`, "
            f"{MOBILITY_MODEL_NAMES.get(mobility, mobility)} mobility"
        )
        field_models = _charge_field_models(medium)
        if field_models:
            summary += " + " + ", ".join(field_models)
        return summary
    if isinstance(medium, ChargeInsulatorMedium):
        return f":math:`\\varepsilon_r` = {_charge_permittivity(medium)}"
    if isinstance(medium, ChargeConductorMedium):
        return (
            f":math:`\\sigma` = {medium.conductivity:.3g} S/:math:`{{\\mu}}m`, "
            f":math:`W` = {medium.work_function:.3g} eV"
        )
    raise TypeError(f"No summary for charge medium type '{type(medium).__name__}'.")


def generate_charge_material_library_doc(fname="./api/charge_material_library.rst"):
    """Write the charge material library reference page.

    Assembled in memory so trailing whitespace can be stripped on the way out:
    the table writer pads every cell to its column width, which would otherwise
    leave a run of spaces at the end of each short row.
    """
    with io.StringIO() as f:
        f.write(CHARGE_LIBRARY_HEADER)

        for abbr, mat in sorted(charge_lib.items(), key=lambda item: item[0].lower()):
            title = mat.name + ' ("' + abbr + '")'
            f.write(title + "\n")
            f.write("=" * len(title) + "\n\n")

            ref_list = []
            code_string = ""
            columns = ["variant", "kind", "model", "ref"]
            name = {
                "variant": "Variant",
                "kind": "Medium",
                "model": "Parameters at 300 K",
                "ref": "Reference",
            }
            rows = []
            width = {col: len(name[col]) + 2 for col in columns}

            # default variant first, the others alphabetically
            for varname, var in sorted(
                mat.variants.items(), key=lambda item: (item[0] != mat.default, item[0].lower())
            ):
                medium = var.medium
                row = {
                    "variant": "``'" + varname + "'``",
                    "kind": ":class:`" + type(medium).__name__ + "`",
                    "model": _charge_medium_summary(medium),
                    "ref": "",
                }
                if varname == mat.default:
                    row["variant"] += " (default)"

                for ref in var.reference or []:
                    if ref not in ref_list:
                        ref_list.append(ref)
                    row["ref"] += "[" + str(ref_list.index(ref) + 1) + "]"

                rows.append(row)
                for col in columns:
                    width[col] = max(width[col], len(row[col]))
                code_string += (
                    ">>> medium = charge_material_library['" + abbr + "']['" + varname + "']\n\n"
                )

            _write_rst_table(f, columns, name, rows, width)

            f.write(CHARGE_LIBRARY_NOTES.get(abbr, ""))

            f.write("Examples:\n\n")
            f.write(code_string)

            _write_references(f, ref_list)

        page = "\n".join(line.rstrip() for line in f.getvalue().split("\n"))

    with open(fname, "w") as f:
        f.write(page)


def main():
    generate_material_library_doc()
    generate_charge_material_library_doc()


if __name__ == "__main__":
    main()
