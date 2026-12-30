"""UI boundary for the shared v1 envelope. No fieldkit implementation lives here."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Amount = Annotated[int, Field(strict=True, ge=0, le=10000000)]
Name = Annotated[str, Field(max_length=40)]
Operation = Literal[
    "validate_pin", "rank_entrances", "plan_route", "process_trace", "audit_trip", "benchmark"
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


FIXTURE, RECORDED, REAL_MAP = "neelkamal-fixture/1", "last_mile_synthetic", "vadodara_demo"
# What each map offers. West, south, east, north bounds keep test pins on the map.
CHOICES = {
    FIXTURE: {
        "scenario": {
            "base",
            "u_turn_blocked",
            "conflicting_address",
            "expired_gate_report",
            "u_turn_blocked_expired_report",
            "lift_outage",
            "tower_c",
        },
        "pickup": {"auto", "tawa-service-door", "tawa-dining-door"},
        "destination": {"auto", "east-gate", "west-gate"},
        "address_id": {"fixture", "en", "hi", "gu", "conflict", "unknown", "a", "c"},
    },
    REAL_MAP: {
        "scenario": {"base", "wrong_pin", "conflicting_address", "gate_closed", "all_gates_closed"},
        "pickup": {"auto", "vuda-road", "signet-plaza"},
        "destination": {"auto", "south-gate", "north-gate"},
        "address_id": {"fixture", "en", "hi", "gu", "conflict", "unknown"},
    },
}
BOUNDS = {FIXTURE: (73.194, 22.297, 73.206, 22.308), REAL_MAP: (73.128, 22.313, 73.142, 22.326)}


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
    # Case checks these against the chosen dataset.
    scenario: Name = "base"
    pickup: Name = "auto"
    destination: Name = "auto"
    mode: Literal["scooter", "motorcycle", "car", "walking"] = "scooter"
    address_id: Name = "fixture"
    position: (
        tuple[Annotated[float, Field(ge=-180, le=180)], Annotated[float, Field(ge=-90, le=90)]]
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
    dataset_id: Literal["neelkamal-fixture/1", "last_mile_synthetic", "vadodara_demo"]
    inputs: Inputs
    options: Options

    @model_validator(mode="after")
    def dataset(self):
        allowed = (RECORDED, REAL_MAP) if self.operation == "benchmark" else (FIXTURE, REAL_MAP)
        if self.dataset_id not in allowed:
            raise ValueError("Dataset not available for operation")
        if self.dataset_id == RECORDED:
            return self
        for name, choices in CHOICES[self.dataset_id].items():
            if getattr(self.inputs, name) not in choices:
                raise ValueError("Option not available for dataset")
        if self.inputs.position:
            (lon, lat), (west, south, east, north) = self.inputs.position, BOUNDS[self.dataset_id]
            if not (west <= lon <= east and south <= lat <= north):
                raise ValueError("Position outside the demo area")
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
