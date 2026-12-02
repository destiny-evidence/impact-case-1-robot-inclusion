from abc import ABC, abstractmethod
from typing import cast
from uuid import UUID

from destiny_sdk.enhancements import AbstractContentEnhancement, BibliographicMetadataEnhancement, Enhancement
from destiny_sdk.robots import RobotAutomationIn

from app.util.chain import ChainRunner, Task, Trigger


class ClassificationRunner(ChainRunner, ABC):
    """A robot that classifies the title and abstract of references an upstream robot included."""

    missing_inputs_reason = "Missing title or abstract"

    @property
    @abstractmethod
    def trigger(self) -> Trigger: ...

    def _is_triggered(self, enhancements: list[Enhancement]) -> bool:
        return self.trigger.is_set(enhancements)

    def _task(self, reference_id: UUID, enhancements: list[Enhancement], supersedes: UUID | None) -> Task | None:
        titles = [e for e in enhancements if isinstance(e.content, BibliographicMetadataEnhancement) and e.content.title is not None]
        abstracts = [e for e in enhancements if isinstance(e.content, AbstractContentEnhancement) and e.content.abstract is not None]
        if not titles or not abstracts:
            return None

        title, abstract = titles[-1], abstracts[-1]
        text = f"{cast('BibliographicMetadataEnhancement', title.content).title} {cast('AbstractContentEnhancement', abstract.content).abstract}"
        if len(text) < self.settings.min_text_length:
            return None
        return Task(reference_id=reference_id, supersedes=supersedes, derived_from=[cast("UUID", title.id), cast("UUID", abstract.id)], text=text)

    def _automation_query(self) -> RobotAutomationIn:
        """Trigger on any write by the upstream robot, so exclusions and tombstones reach this robot too."""
        return RobotAutomationIn(
            robot_id=self.settings.robot_id,
            query={
                "bool": {
                    "must": [
                        {
                            "nested": {
                                "path": "changeset.enhancements",
                                "query": {"term": {"changeset.enhancements.source": self.trigger.source}},
                            }
                        }
                    ]
                },
            },
        )
