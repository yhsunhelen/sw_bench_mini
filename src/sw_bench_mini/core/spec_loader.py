"""Load spec YAML files into typed TemporalSpec and AtomicProposition objects."""
from pathlib import Path
import yaml

from sw_bench_mini.core.data_types import AtomicProposition, SpecRegistry, TemporalSpec

_REQUIRED_SPEC_FIELDS = {
    "id", "name", "environment", "level",
    "category", "propositions", "natural_language",
}


def load_spec_file(path: str | Path) -> dict:
    """Return the raw YAML content of a spec file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_atomic_propositions(raw: dict) -> list[AtomicProposition]:
    """Parse the atomic_propositions list from raw YAML."""
    return [
        AtomicProposition(
            name=p["name"],
            type=p["type"],
            source=p["source"],
            definition=p["definition"],
        )
        for p in raw.get("atomic_propositions", [])
    ]


def parse_specs(raw: dict) -> list[TemporalSpec]:
    """Parse the specs list from raw YAML, enforcing required field presence."""
    specs: list[TemporalSpec] = []
    for s in raw.get("specs", []):
        missing = _REQUIRED_SPEC_FIELDS - s.keys()
        if missing:
            spec_id = s.get("id", "<unknown>")
            raise ValueError(f"Spec '{spec_id}' is missing required fields: {missing}")
        specs.append(
            TemporalSpec(
                id=s["id"],
                name=s["name"],
                environment=s["environment"],
                level=s["level"],
                category=s["category"],
                natural_language=s["natural_language"],
                propositions=s["propositions"],
                ltl=s.get("ltl"),
                bounded_stl=s.get("bounded_stl"),
                preferred_logic=s.get("preferred_logic", "LTL"),
                params=s.get("params", {}),
            )
        )
    return specs


def _load_one_spec_file(
    path: str | Path,
) -> tuple[str, list[TemporalSpec], list[AtomicProposition]]:
    """
    Load a single spec file.

    Returns (environment_name, specs, propositions).
    Raises ValueError if any spec declares a different environment than the file header.
    """
    raw = load_spec_file(path)
    file_env: str = raw.get("environment", "")
    specs = parse_specs(raw)
    props = parse_atomic_propositions(raw)

    for spec in specs:
        if spec.environment != file_env:
            raise ValueError(
                f"Spec '{spec.id}' in '{path}' declares environment "
                f"'{spec.environment}' but the file header declares '{file_env}'"
            )

    return file_env, specs, props


def build_registry(spec_file_paths: list[str | Path]) -> SpecRegistry:
    """
    Load all spec files and return a SpecRegistry.

    Propositions are scoped per environment: propositions declared in a file
    for environment E are only available to specs bound to E.
    """
    all_specs: list[TemporalSpec] = []
    props_by_env: dict[str, list[AtomicProposition]] = {}

    for path in spec_file_paths:
        env, specs, props = _load_one_spec_file(path)
        all_specs.extend(specs)
        if env:
            props_by_env.setdefault(env, []).extend(props)

    return SpecRegistry(specs=all_specs, propositions_by_env=props_by_env)
