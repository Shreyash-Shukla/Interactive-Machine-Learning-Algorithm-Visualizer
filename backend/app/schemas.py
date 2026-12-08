from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class Point(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    x: float = Field(ge=-1e12, le=1e12)
    y: float = Field(ge=-1e12, le=1e12)


class LabeledPoint(Point):
    label: str = Field(min_length=1, max_length=60)

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Label must not be blank")
        return stripped


class TrainRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    points: list[Point] = Field(min_length=2, max_length=5000)
    learning_rate: Literal[0.01, 0.05, 0.1] = 0.05
    epochs: Literal[100, 300, 500, 1000] = 500


class KMeansRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    points: list[Point] = Field(min_length=2, max_length=5000)
    clusters: Literal[2, 3, 4, 5] = 3
    max_iterations: Literal[10, 20, 30] = 20


class LogisticRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, extra="forbid")
    points: list[LabeledPoint] = Field(min_length=2, max_length=5000)
    learning_rate: Literal[0.05, 0.1, 0.25, 0.5] = 0.25
    epochs: Literal[100, 300, 500, 1000] = 300


class LoginRequest(BaseModel):
    password: str = Field(min_length=1, max_length=1024)
