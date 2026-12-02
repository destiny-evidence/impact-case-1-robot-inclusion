import logging
from uuid import UUID

from destiny_sdk.enhancements import Enhancement, EnhancementContent, TombstoneEnhancement
from destiny_sdk.robots import LinkedRobotError
from destiny_sdk.visibility import Visibility

from .util import list_or_none

_logger = logging.getLogger(__name__)


class FailureRateThresholdExceededError(RuntimeError):
    pass


class ResultHandler:
    def __init__(
        self,
        robot_name: str,
        robot_version: str,
        enhancement_visibility: Visibility,
        max_batch_failure_rate: float | None = None,
        n_total: int | None = None,
        check_unique_reference_id: bool = False,
        logger: logging.Logger | None = None,
    ) -> None:
        self.logger = logger or _logger
        self.robot_name = robot_name
        self.robot_version = robot_version
        self.enhancement_visibility = enhancement_visibility
        self.max_batch_failure_rate = max_batch_failure_rate
        self.n_total = n_total
        self.check_unique_reference_id = check_unique_reference_id

        self.enhancements: dict[UUID, Enhancement] = {}
        self.retractions: dict[UUID, Enhancement] = {}
        self.skipped: dict[UUID, str | None] = {}
        self.errors: dict[UUID, LinkedRobotError] = {}
        self.n_received = 0

    def _assert_unique_id(self, reference_id: UUID) -> bool:
        if self.check_unique_reference_id and (reference_id in self.enhancements or reference_id in self.retractions or reference_id in self.errors):
            raise AssertionError("There should only be one `Enhancement` (or error) per `Reference?`")
        return True

    def enhance(
        self,
        reference_id: UUID,
        content: EnhancementContent,
        supersedes: UUID | None = None,
        derived_from: UUID | list[UUID] | None = None,
    ) -> None:
        """Add enhancement to reference."""
        self.n_received += 1
        self._assert_unique_id(reference_id)
        self.enhancements[reference_id] = Enhancement(
            reference_id=reference_id,
            source=self.robot_name,
            visibility=self.enhancement_visibility,
            robot_version=self.robot_version,
            supersedes=supersedes,
            derived_from=list_or_none(derived_from),
            content=content,
        )

    def retract(
        self,
        reference_id: UUID,
        supersedes: UUID,
        reason: str | None = None,
        derived_from: UUID | list[UUID] | None = None,
    ) -> None:
        """Mark reference enhancement as obsolete ('tombstoned')."""
        self.n_received += 1
        self._assert_unique_id(reference_id)

        if supersedes is None:
            # This should never happen, checking just in case there's a runtime error
            self.fail(reference_id=reference_id, reason="Failed to set `TombstoneEnhancement` due to missing supersession ID.")
            return

        self.retractions[reference_id] = Enhancement(
            reference_id=reference_id,
            source=self.robot_name,
            visibility=self.enhancement_visibility,
            robot_version=self.robot_version,
            supersedes=supersedes,
            derived_from=list_or_none(derived_from),
            content=TombstoneEnhancement(reason=reason),
        )

    def skip(self, reference_id: UUID, reason: str | None = None) -> None:
        """Mark reference as neither failed, superseded, or enhanced."""
        self.n_received += 1
        self._assert_unique_id(reference_id)
        self.skipped[reference_id] = reason

    def fail(self, reference_id: UUID, reason: str | None = None, error: LinkedRobotError | None = None) -> None:
        """Mark reference as failed."""
        self.n_received += 1
        self._assert_unique_id(reference_id)
        if error is not None:
            self.errors[reference_id] = error
        else:
            self.errors[reference_id] = LinkedRobotError(reference_id=reference_id, message=reason or "Encountered unspecified error.")

        if self.max_batch_failure_rate and self.n_total and (failure_rate := len(self.errors) / self.n_total) > self.max_batch_failure_rate:
            raise FailureRateThresholdExceededError(f"Failed to enhance over {failure_rate:.2%} of references.")

    def prepare_response(self) -> list[Enhancement | LinkedRobotError]:
        """Get prepared references to submit to ODS and log basic statistics."""
        self.logger.info(
            f"Received {self.n_received:,} ({(self.n_total or -1):,}) references of which "
            f"{len(self.enhancements):,} wil get an enhancement, "
            f"{len(self.retractions):,} will be retracted ('tombstoned'), "
            f"{len(self.errors):,} encountered an error during processing, and "
            f"{len(self.skipped):,} were skipped.",
        )
        return [*self.errors.values(), *self.enhancements.values(), *self.retractions.values()]
