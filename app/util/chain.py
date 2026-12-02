"""Robots that keep at most one live enhancement per reference."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import cast
from uuid import UUID

from destiny_sdk.enhancements import AnnotationEnhancement, BooleanAnnotation, Enhancement
from destiny_sdk.references import Reference

from .enhancements import FailureRateThresholdExceededError, ResultHandler
from .runner import Runner


@dataclass(frozen=True)
class Trigger:
    """A True boolean annotation from an upstream robot that tells this robot to act on a reference."""

    source: str
    scheme: str
    label: str

    def is_set(self, enhancements: list[Enhancement]) -> bool:
        return any(
            enhancement.source == self.source
            and isinstance(enhancement.content, AnnotationEnhancement)
            and any(
                isinstance(annotation, BooleanAnnotation) and annotation.scheme == self.scheme and annotation.label == self.label and annotation.value
                for annotation in enhancement.content.annotations
            )
            for enhancement in enhancements
        )


@dataclass(frozen=True)
class Task:
    """A reference to write a new enhancement for."""

    reference_id: UUID
    supersedes: UUID | None
    derived_from: list[UUID] = field(default_factory=list)
    # Classifier input; empty for robots that don't classify.
    text: str = ""


def live_enhancements(reference: Reference) -> list[Enhancement]:
    """
    Return the reference's own enhancements that nothing supersedes.

    The repository sends robots only the head of each chain, and hides chains withdrawn by a tombstone.
    Enhancements of merged duplicates carry another reference id and are left out.
    """
    enhancements = reference.enhancements or []
    superseded = {enhancement.supersedes for enhancement in enhancements if enhancement.supersedes is not None}
    return [enhancement for enhancement in enhancements if enhancement.reference_id == reference.id and enhancement.id not in superseded]


class ChainRunner(Runner, ABC):
    """
    A robot that keeps at most one live enhancement per reference, by two rules.

    - If the reference does not trigger the robot, or lacks the robot's inputs, tombstone the robot's
      existing enhancement, or skip the reference if there is none.
    - Otherwise write a new enhancement, superseding the existing one.

    A robot can also skip a reference it would otherwise enhance, based on its existing enhancement.

    Robots never see tombstoned chains, so an upstream exclusion, an upstream tombstone and no upstream
    enhancement at all look the same here and are all handled by the first rule.
    """

    untriggered_reason = "Excluded upstream"
    missing_inputs_reason = "Missing inputs"

    @property
    @abstractmethod
    def source(self) -> str: ...

    @property
    @abstractmethod
    def max_failure_rate(self) -> float | None: ...

    @abstractmethod
    def _is_triggered(self, enhancements: list[Enhancement]) -> bool: ...

    @abstractmethod
    def _task(self, reference_id: UUID, enhancements: list[Enhancement], supersedes: UUID | None) -> Task | None:
        """Build the task for a triggered reference, or None if its inputs are missing."""

    @abstractmethod
    async def _enhance(self, results: ResultHandler, tasks: list[Task]) -> None:
        """Record one result per task."""

    def _skip_reason(self, existing: Enhancement) -> str | None:
        """Reason to keep the existing enhancement instead of replacing it, if any."""
        return None

    def _plan(self, reference: Reference, results: ResultHandler) -> Task | None:
        """Record a tombstone, skip or error for the reference, or return the task to enhance it."""
        enhancements = live_enhancements(reference)
        own = [enhancement for enhancement in enhancements if enhancement.source == self.source]
        if len(own) > 1:
            results.fail(reference_id=reference.id, reason=f"Found {len(own)} live enhancements from {self.source}, expected at most one.")
            return None
        existing = own[0] if own else None

        triggered = self._is_triggered(enhancements)
        task = self._task(reference.id, enhancements, supersedes=existing.id if existing else None) if triggered else None
        if task is None:
            if existing is None:
                results.skip(reference_id=reference.id)
            else:
                reason = self.missing_inputs_reason if triggered else self.untriggered_reason
                results.retract(reference_id=reference.id, supersedes=cast("UUID", existing.id), reason=reason)
            return None

        if existing is not None and (skip_reason := self._skip_reason(existing)):
            results.skip(reference_id=reference.id, reason=skip_reason)
            return None
        return task

    async def _loop_task(self) -> bool:
        """Task for single loop of the enhancement runner."""
        batch_info, references = await self.repository.get_next_batch()
        if batch_info is None or references is None:
            self.loop_logger.debug("No batches available")
            return False

        results = ResultHandler(
            robot_name=self.source,
            robot_version=self.settings.robot_version,
            enhancement_visibility=self.settings.enhancement_visibility,
            max_batch_failure_rate=self.max_failure_rate,
            n_total=len(references),
            check_unique_reference_id=True,
            logger=self.loop_logger.getChild("results"),
        )

        tasks: list[Task] = []
        for reference in references:
            try:
                if task := self._plan(reference, results):
                    tasks.append(task)
            except FailureRateThresholdExceededError:
                # Leave the batch unsubmitted so its lease lapses and it is redelivered.
                raise
            except Exception as e:  # noqa: BLE001
                results.fail(reference_id=reference.id, reason=f"Failed to process reference: {e}")

        if tasks:
            await self._enhance(results, tasks)

        enhancements = results.prepare_response()
        await self.repository.submit_enhancements(batch_info=batch_info, enhancements=enhancements)
        self.loop_logger.info(f"Submitted {len(enhancements):,} enhancements.")
        return True
