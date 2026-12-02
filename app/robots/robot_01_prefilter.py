"""Pre-filter robot using cheap and simple high-recall model."""

from itertools import batched

from destiny_sdk.enhancements import AnnotationEnhancement, BooleanAnnotation

from app.classifiers import load_classifier
from app.classifiers.runner import ClassificationRunner
from app.util.chain import Task, Trigger
from app.util.enhancements import ResultHandler


class EnhancementRunner(ClassificationRunner):
    def __init__(self, name: str) -> None:
        super().__init__(name=name)
        self.classifier = load_classifier(path=self.settings.model_prefilter)

    @property
    def source(self) -> str:
        return self.settings.robot_name_prefilter

    @property
    def trigger(self) -> Trigger:
        return Trigger(source=self.settings.robot_name_query, scheme=self.settings.annotation_scheme_query, label=self.settings.annotation_label_query)

    @property
    def max_failure_rate(self) -> float | None:
        return self.settings.max_failure_rate_prefilter

    async def _enhance(self, results: ResultHandler, tasks: list[Task]) -> None:
        for index, batch in enumerate(batched(tasks, self.settings.batch_size_prefilter, strict=False)):
            with self.tracer.start_as_current_span("prefilter.predict") as span:
                span.set_attribute("app.batch.index", index)
                span.set_attribute("app.reference.count", len(batch))

                try:
                    scores = self.classifier.predict_proba([task.text for task in batch])
                except Exception as e:  # noqa: BLE001
                    for task in batch:
                        results.fail(reference_id=task.reference_id, reason=f"Failed to classify: {e}")
                    continue

                span.set_attribute("app.prefilter.included", int((scores > self.classifier.threshold_).sum()))
                for task, score in zip(batch, scores, strict=True):
                    results.enhance(
                        reference_id=task.reference_id,
                        content=AnnotationEnhancement(
                            annotations=[
                                BooleanAnnotation(
                                    scheme=self.settings.annotation_scheme_incl,
                                    label=self.settings.annotation_label_prefilter,
                                    value=score > self.classifier.threshold_,
                                    score=score,
                                )
                            ],
                        ),
                        supersedes=task.supersedes,
                        derived_from=task.derived_from,
                    )
