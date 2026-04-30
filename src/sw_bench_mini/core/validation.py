"""Validate a SpecRegistry against benchmark config rules."""
from sw_bench_mini.core.data_types import AtomicProposition, SpecRegistry, TemporalSpec


def validate_registry(registry: SpecRegistry, enabled_spec_ids: list[str]) -> list[str]:
    """
    Return a list of validation error messages; an empty list means valid.

    Rules enforced:
    1. Every spec has all required fields populated (non-empty).
    2. No duplicate spec ids.
    3. Every proposition used by a spec is defined for that spec's environment.
    4. Every spec binds to exactly one environment (non-empty string).
    5. Every spec binds to exactly one level (non-empty string).
    6. Every enabled spec id exists in the registry.
    """
    errors: list[str] = []
    seen_ids: set[str] = set()

    for spec in registry.specs:
        sid = spec.id or "<missing id>"

        # Rule 1 + 4 + 5: required non-empty fields
        for field_name, value in [
            ("id", spec.id),
            ("name", spec.name),
            ("environment", spec.environment),
            ("level", spec.level),
            ("category", spec.category),
            ("natural_language", spec.natural_language),
        ]:
            if not value:
                errors.append(f"Spec '{sid}' has empty or missing field '{field_name}'")

        if not spec.propositions:
            errors.append(f"Spec '{sid}' has an empty propositions list")

        # Rule 2: duplicate ids
        if spec.id in seen_ids:
            errors.append(f"Duplicate spec id: '{spec.id}'")
        seen_ids.add(spec.id)

        # Rule 3: propositions must be defined for spec's environment
        env_prop_names = {p.name for p in registry.get_propositions(spec.environment)}
        for prop in spec.propositions:
            if prop not in env_prop_names:
                errors.append(
                    f"Spec '{spec.id}' uses proposition '{prop}' which is not defined "
                    f"for environment '{spec.environment}'"
                )

    # Rule 6: enabled specs must exist
    for sid in enabled_spec_ids:
        if not registry.contains(sid):
            errors.append(f"Enabled spec '{sid}' not found in any spec file")

    return errors


def validate_specs(
    specs: list[TemporalSpec],
    propositions: list[AtomicProposition],
    enabled_spec_ids: list[str],
) -> list[str]:
    """
    Backward-compatible wrapper.

    Assigns all propositions to every environment declared by the given specs,
    then delegates to validate_registry.
    """
    envs = {s.environment for s in specs}
    props_by_env = {env: list(propositions) for env in envs}
    registry = SpecRegistry(specs=specs, propositions_by_env=props_by_env)
    return validate_registry(registry, enabled_spec_ids)
