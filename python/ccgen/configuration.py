"""Supported Planck emitter configurations, validated before equation generation."""


def validate_planck_configuration(
    *, spin_adapt: bool | None = None, ucc: bool = False,
    dressing: str | None = None, dress_operators: bool = False,
) -> tuple[bool, str]:
    """Return the resolved RCC/UCC spin mode and dressing route.

    The retired switches remain accepted as arguments only to give existing
    callers a migration error instead of silently changing their calculations.
    """
    if dress_operators or dressing == "recognized":
        raise ValueError(
            "recognized dressing (including dress_operators=True) is retired: "
            "it produces incorrect kernels. Use dressing='derived' or 'none'. "
            "Historical experiments use ccgen.reproduction.print_historical_cpp_planck.")
    if dressing not in (None, "none", "derived"):
        raise ValueError(f"dressing must be none/derived, got {dressing!r}")
    if spin_adapt is None:
        spin_adapt = not ucc
    if ucc and spin_adapt:
        raise ValueError("ucc and spin_adapt=True are mutually exclusive; use ucc=True alone.")
    if not ucc and not spin_adapt:
        raise ValueError(
            "spin_adapt=False for RCC is retired: raw spin-orbital equations "
            "bound to spatial storage produce incorrect energies. Omit spin_adapt "
            "or use spin_adapt=True. Historical experiments use "
            "ccgen.reproduction.print_historical_cpp_planck.")
    return spin_adapt, dressing or "none"
