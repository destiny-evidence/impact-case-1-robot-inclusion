"""Query robot: flags references that the climate and health search query matches."""

import re
from enum import Enum
from typing import cast
from uuid import UUID

from destiny_sdk.enhancements import AbstractContentEnhancement, AnnotationEnhancement, BooleanAnnotation, Enhancement
from destiny_sdk.robots import RobotAutomationIn

from app.util.chain import ChainRunner, Task
from app.util.enhancements import ResultHandler


class EnhancementRunnerMode(str, Enum):  # noqa: UP042
    """Enum for types of runners."""

    match = "match"
    unmatch = "unmatch"


class EnhancementRunner(ChainRunner):
    """
    Runner for setting the climate and health query flag (top-level community scope).

    The mode says whether the search query matches the references in a batch: `match` writes the query
    annotation, superseding any existing one so `derived_from` follows the current abstract, and `unmatch`
    tombstones it.
    """

    untriggered_reason = "No longer matches the search query"

    def __init__(self, name: str, mode: EnhancementRunnerMode) -> None:
        super().__init__(name=name)
        self.mode = mode
        with self.settings.search_query.open("r") as fp:
            self.query = fp.read()
            self.flat_query = re.sub(r"\s+", " ", self.query)

    def _automation_query(self) -> RobotAutomationIn:
        # Triggers on updated abstracts that match the search query
        match_query = {
            "bool": {
                "must": [
                    {
                        "nested": {
                            "path": "changeset.enhancements",
                            "query": {"term": {"changeset.enhancements.content.enhancement_type": "abstract"}},
                        }
                    },
                    {
                        "simple_query_string": {
                            "query": self.flat_query,
                            "fields": ["changeset.enhancements.content.text"],
                        }
                    },
                ]
            }
        }

        # Triggers on updated abstracts that no longer match, on references carrying our annotation
        unmatch_query = {
            "bool": {
                "must": [
                    # Loop-breaker: only trigger when an abstract actually changed
                    {
                        "nested": {
                            "path": "changeset.enhancements",
                            "query": {"term": {"changeset.enhancements.content.enhancement_type": "abstract"}},
                        }
                    },
                    # Document currently has this robot's annotation
                    {
                        "nested": {
                            "source": {"term": {"reference.enhancements.source": self.settings.robot_name_query}},
                            "label": {"term": {"reference.enhancements.content.annotations.label": self.settings.annotation_label_query}},
                        }
                    },
                ],
                "must_not": [
                    # The updated abstract no longer matches the search query
                    {
                        "simple_query_string": {
                            "query": self.flat_query,
                            "fields": ["changeset.enhancements.content.text"],
                        }
                    },
                    # Optional Case 6 guard: exclude documents already have a TombstoneEnhancement for this rule
                    # Not including this, could be there is a superseded TombstoneEnhancement (i.e. resurrection)
                    # {"term": {"enhancements.content.enhancement_type": "EnhancementType.TOMBSTONE"}}
                ],
            }
        }

        return RobotAutomationIn(
            robot_id=self.settings.robot_id,
            query=match_query if self.mode == EnhancementRunnerMode.match else unmatch_query,
        )

    @property
    def source(self) -> str:
        return self.settings.robot_name_query

    @property
    def max_failure_rate(self) -> float | None:
        return self.settings.max_failure_rate_query

    def _is_triggered(self, enhancements: list[Enhancement]) -> bool:
        return self.mode == EnhancementRunnerMode.match

    def _task(self, reference_id: UUID, enhancements: list[Enhancement], supersedes: UUID | None) -> Task:
        abstracts = [cast("UUID", e.id) for e in enhancements if isinstance(e.content, AbstractContentEnhancement) and e.content.abstract is not None]
        return Task(reference_id=reference_id, supersedes=supersedes, derived_from=abstracts)

    async def _enhance(self, results: ResultHandler, tasks: list[Task]) -> None:
        content = AnnotationEnhancement(
            annotations=[BooleanAnnotation(scheme=self.settings.annotation_scheme_query, label=self.settings.annotation_label_query, value=True)],
        )
        for task in tasks:
            results.enhance(reference_id=task.reference_id, content=content, supersedes=task.supersedes, derived_from=task.derived_from)
