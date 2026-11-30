from datetime import datetime
from enum import Enum
from typing import Any, Optional
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from app.schemas.job import JobStatus


class BanditAlgorithm(str, Enum):
    BOTH = "both"
    THOMPSON_SAMPLING = "thompson_sampling"
    UCB1 = "ucb1"


class BanditArmConfig(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    true_reward_rate: Optional[float] = Field(default=None, ge=0.0, le=1.0)


class BanditRequest(BaseModel):
    session_id: Optional[str] = Field(default=None, min_length=1, max_length=64)
    algorithm: BanditAlgorithm = BanditAlgorithm.BOTH
    reward_metric: str = Field(default="converted", min_length=1, max_length=64)

    # Mode 1: Simulation with known arm reward probabilities
    arms: Optional[list[BanditArmConfig]] = None
    rounds: int = Field(default=1000, ge=10, le=10000)

    # Mode 2: Observed dataset replay (study_design='bandit')
    dataset_id: Optional[UUID] = None
    arm_column: str = Field(default="arm", min_length=1)
    reward_column: str = Field(default="reward", min_length=1)

    # Algorithm hyperparameters
    prior_alpha: float = Field(default=1.0, gt=0.0, le=100.0)
    prior_beta: float = Field(default=1.0, gt=0.0, le=100.0)
    ucb_c: float = Field(default=1.0, gt=0.0, le=5.0)
    random_state: int = Field(default=42, ge=0, le=100000)

    @model_validator(mode="after")
    def validate_mode(self):
        if self.dataset_id is None and not self.arms:
            raise ValueError("Provide either arms (simulation) or dataset_id (observed dataset).")
        if self.dataset_id is not None and self.arms is not None:
            raise ValueError("Provide either arms or dataset_id, not both.")
        if self.arms is not None:
            if len(self.arms) < 2:
                raise ValueError("At least 2 arms are required for Multi-Armed Bandits.")
            names = [a.name.strip() for a in self.arms]
            if len(set(names)) != len(names):
                raise ValueError("Arm names must be unique.")
            for a in self.arms:
                if a.true_reward_rate is None:
                    raise ValueError(
                        f"Arm '{a.name}' requires true_reward_rate in [0, 1] for simulation mode."
                    )
        return self


class BanditEnqueueResponse(BaseModel):
    run_id: UUID
    job_id: UUID
    status: JobStatus
    algorithm: BanditAlgorithm
    source_label: str


class BanditEventResponse(BaseModel):
    id: UUID
    run_id: UUID
    algorithm: str
    pull_number: int
    selected_arm: str
    reward: int
    propensity: float
    cumulative_reward: int
    cumulative_regret: Optional[float] = None
    arm_allocations: dict[str, float]
    event_timestamp: datetime
