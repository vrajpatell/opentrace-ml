"""UI boundary for the shared v1 envelope. No fieldkit implementation lives here."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Amount = Annotated[int, Field(strict=True, ge=0, le=10000000)]
Operation = Literal[
    "validate_pin", "rank_entrances", "plan_route", "process_trace", "audit_trip", "benchmark"
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Card(Strict):
    base: Amount = 3000
    threshold_m: Annotated[int, Field(strict=True, gt=0, le=50000)] = 500
    first: Amount = 800
    next: Amount = 1000
    wait_rate: Amount = 100
    wait_s: Amount = 300
    incentive: Amount = 0
    reported: Amount = 4000
    basis: Literal["matched_network", "cleaned_gps"] = "matched_network"


class Inputs(Strict):
    scenario: Literal[
        "base",
        "u_turn_blocked",
        "conflicting_address",
        "expired_gate_report",
        "u_turn_blocked_expired_report",
        "lift_outage",
        "tower_c",
    ] = "base"
    pickup: Literal["auto", "tawa-service-door", "tawa-dining-door"] = "auto"
    destination: Literal["auto", "east-gate", "west-gate"] = "auto"
    mode: Literal["scooter", "motorcycle", "car", "walking"] = "scooter"
    address_id: Literal["fixture", "en", "hi", "gu", "conflict", "unknown", "a", "c"] = "fixture"
    position: (
        tuple[
            Annotated[float, Field(ge=73.194, le=73.206)],
            Annotated[float, Field(ge=22.297, le=22.308)],
        ]
        | None
    ) = None
    accuracy_m: float = Field(default=12, gt=0, le=200)
    signal: Literal["clean", "jump", "drift", "outage", "gps_gap"] = "clean"
    card: Card = Field(default_factory=Card)


class Options(Strict):
    pass


class Case(Strict):
    schema_version: Literal["1.0"]
    operation: Operation
    dataset_id: Literal["neelkamal-fixture/1", "last_mile_synthetic"]
    inputs: Inputs
    options: Options

    @model_validator(mode="after")
    def dataset(self):
        if (self.operation == "benchmark") != (self.dataset_id == "last_mile_synthetic"):
            raise ValueError("Dataset not available for operation")
        return self


class Collection(BaseModel):
    type: Literal["FeatureCollection"]
    features: list[dict]


class Result(BaseModel):
    schema_version: Literal["1.0"]
    status: Literal["ok", "needs_confirmation", "unavailable", "error"]
    data: dict
    geojson: Collection
    warnings: list[str]
    provenance: dict
    metrics: dict


def envelope(data, source, *, status="ok", features=(), warnings=(), metrics=None):
    return Result(
        schema_version="1.0",
        status=status,
        data=data,
        geojson=Collection(type="FeatureCollection", features=list(features)),
        warnings=list(warnings),
        provenance=source,
        metrics=metrics or {},
    ).model_dump()
