"""Versioned scientific configuration for broker-backed acquisition.

This configuration is not an authorization grant. Resource limits and provider
selection are supplied independently by trusted execution code.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def fingerprint(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _finite_number(value: object) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _identifier(value: object) -> bool:
    return isinstance(value, str) and bool(value) and value == value.strip() and len(value) <= 128


def _strict_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("Duplicate JSON field.")
        out[key] = value
    return out


def _reject_constant(value: str) -> None:
    raise ValueError("Nonfinite JSON number.")


def _read_json(text: str) -> Any:
    return json.loads(text, object_pairs_hook=_strict_object, parse_constant=_reject_constant)


def _validate_json_value(value: Any) -> None:
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings.")
        for item in value.values():
            _validate_json_value(item)
    elif isinstance(value, list):
        for item in value:
            _validate_json_value(item)
    elif value is not None and type(value) not in (str, bool, int, float):
        raise ValueError("Expected a JSON-compatible value.")


def _object_json(value: object) -> str:
    # Round-trip via JSON so mutable caller dictionaries cannot enter a request.
    if not isinstance(value, str):
        raise ValueError("Expected an encoded JSON object.")
    obj = _read_json(value)
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object.")
    return canonical_json(obj)


@dataclass(frozen=True, slots=True)
class AcquisitionRequest:
    """Immutable scientific intent with absolute, half-open observation bounds.

    JSON objects are stored canonically as strings to preserve immutability.
    ``to_dict`` and ``from_dict`` expose the ordinary JSON-object representation.
    Reserved context fields do not imply their execution is supported.
    """

    survey: str
    model_id: str
    model_version: str
    taxonomy_id: str
    start_jd: float
    end_jd: float
    population: str
    policy: str
    budget: int
    seed: int | None = None
    execution_mode: str = "diagnostic"
    unit: str = "object"
    policy_parameters_json: str = "{}"
    filters_json: str = "{}"
    freshness_requirements_json: str = "{}"
    campaign_id: str | None = None
    programme_id: str | None = None
    programme_config_version: str | None = None
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported acquisition request schema.")
        for name in ("survey", "model_id", "model_version", "taxonomy_id", "population", "policy"):
            if not _identifier(getattr(self, name)):
                raise ValueError(f"Invalid {name}.")
        if not (_finite_number(self.start_jd) and _finite_number(self.end_jd)
                and 0 < self.start_jd < self.end_jd):
            raise ValueError("Expected finite positive start_jd < end_jd.")
        object.__setattr__(self, "start_jd", float(self.start_jd))
        object.__setattr__(self, "end_jd", float(self.end_jd))
        if self.unit != "object":
            raise ValueError("Only object-level acquisition is supported.")
        if type(self.budget) is not int or self.budget <= 0:
            raise ValueError("Budget must be a positive integer.")
        if self.seed is not None and (type(self.seed) is not int or self.seed < 0):
            raise ValueError("Seed must be a nonnegative integer or null.")
        if self.execution_mode not in ("diagnostic", "validated"):
            raise ValueError("Unknown acquisition execution mode.")
        for name in ("policy_parameters_json", "filters_json", "freshness_requirements_json"):
            object.__setattr__(self, name, _object_json(getattr(self, name)))
        for name in ("campaign_id", "programme_id", "programme_config_version"):
            value = getattr(self, name)
            if value is not None and not _identifier(value):
                raise ValueError(f"Invalid {name}.")
        if (self.programme_id is None) != (self.programme_config_version is None):
            raise ValueError("Programme identity and configuration version must be supplied together.")

    def to_dict(self) -> dict[str, Any]:
        body = asdict(self)
        for name in ("policy_parameters", "filters", "freshness_requirements"):
            body[name] = _read_json(body.pop(f"{name}_json"))
        return body

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AcquisitionRequest:
        if not isinstance(value, dict):
            raise ValueError("Expected a scientific request object.")
        body = dict(value)
        if any(not isinstance(name, str) or name.endswith("_json") for name in body):
            raise ValueError("Use JSON objects for request parameters.")
        for name in ("policy_parameters", "filters", "freshness_requirements"):
            obj = body.pop(name, {})
            if not isinstance(obj, dict):
                raise ValueError(f"Expected a JSON object for {name}.")
            _validate_json_value(obj)
            body[f"{name}_json"] = canonical_json(obj)
        try:
            return cls(**body)
        except TypeError:
            raise ValueError("Unknown or missing scientific request field.") from None

    @classmethod
    def from_json(cls, text: str) -> AcquisitionRequest:
        return cls.from_dict(_read_json(text))

    @property
    def request_id(self) -> str:
        return fingerprint(self.to_dict())


@dataclass(frozen=True, slots=True)
class ExecutionLimits:
    """Trusted fixture limits, not production capacity recommendations."""

    max_window_days: float
    max_alerts: int
    max_candidates: int
    max_budget: int

    def __post_init__(self) -> None:
        if not _finite_number(self.max_window_days) or self.max_window_days <= 0:
            raise ValueError("Maximum observation window must be finite and positive.")
        for name in ("max_alerts", "max_candidates", "max_budget"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class AttemptIdentity:
    """Optional broker correlation identifiers; neither is an access credential."""

    run_id: str
    attempt_id: str

    def __post_init__(self) -> None:
        if not _identifier(self.run_id) or not _identifier(self.attempt_id):
            raise ValueError("Invalid run or attempt identifier.")
