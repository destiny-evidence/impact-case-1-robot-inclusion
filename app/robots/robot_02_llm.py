"""LLM robot running a cascade of increasingly strict prompts."""

import asyncio
from collections import OrderedDict

from destiny_sdk.enhancements import AnnotationEnhancement, BooleanAnnotation, Enhancement
from litellm.exceptions import BadRequestError
from opentelemetry import trace

from app.classifiers.llm import LLMClassifier, PromptConfig, PromptError
from app.classifiers.runner import ClassificationRunner
from app.util.chain import Task, Trigger
from app.util.enhancements import ResultHandler

# Failures that will recur for a reference no matter how often we retry.
PERMANENT_ERRORS = (BadRequestError, PromptError)


class EnhancementRunner(ClassificationRunner):
    def __init__(self, name: str) -> None:
        super().__init__(name=name)

        self.prompts = OrderedDict(
            [
                (label, LLMClassifier(config=PromptConfig.from_file(config_file), scheme=self.settings.annotation_scheme_incl, label=label))
                for label, config_file in self.settings.prompt_configs.items()
            ],
        )

    @property
    def source(self) -> str:
        return self.settings.robot_name_llm

    @property
    def trigger(self) -> Trigger:
        return Trigger(source=self.settings.robot_name_prefilter, scheme=self.settings.annotation_scheme_incl, label=self.settings.annotation_label_prefilter)

    @property
    def max_failure_rate(self) -> float | None:
        return self.settings.max_failure_rate_llm

    def _skip_reason(self, existing: Enhancement) -> str | None:
        # Temporary: the prompts haven't changed, so a live LLM annotation is still valid.
        return None if self.settings.supersede_existing_llm else "Existing LLM annotation"

    async def _annotate_reference(self, text: str) -> list[BooleanAnnotation]:
        """Run every prompt over one reference, stopping at the first exclusion."""
        annotations = []
        for label, prompt in self.prompts.items():
            with self.tracer.start_as_current_span("llm.prompt") as span:
                span.set_attributes({"app.llm.label": label})
                annotation = await prompt.annotate(text=text)
                span.set_attribute("app.llm.included", annotation.value)
            annotations.append(annotation)
            if not annotation.value:
                break

        if self.settings.set_unseen_false:
            # Downstream robots match on the last label, so mark the prompts we skipped as excluded too.
            excluded_by = annotations[-1].label
            annotations.extend(
                BooleanAnnotation(scheme=self.settings.annotation_scheme_incl, label=label, value=False, data={"skipped": f"excluded by {excluded_by}"})
                for label in list(self.prompts)[len(annotations) :]
            )
        return annotations

    async def _enhance(self, results: ResultHandler, tasks: list[Task]) -> None:
        with self.tracer.start_as_current_span("llm.batch") as span:
            span.set_attribute("app.reference.count", len(tasks))

            # One coroutine per reference, each walking the whole prompt cascade, so a slow
            # prompt only delays its own reference rather than the whole batch.
            outcomes = await asyncio.gather(*(self._annotate_reference(task.text) for task in tasks), return_exceptions=True)

            for task, outcome in zip(tasks, outcomes, strict=True):
                if isinstance(outcome, BaseException):
                    if not isinstance(outcome, PERMANENT_ERRORS):
                        # Raising leaves the batch unsubmitted, so its lease lapses and the repository redelivers it.
                        self.loop_logger.error(f"Abandoning batch for redelivery: {outcome!r}")
                        span.set_status(trace.StatusCode.ERROR, f"abandoned for redelivery: {outcome!r}")
                        raise RuntimeError("Encountered transient error in LLM classifier.")

                    results.fail(reference_id=task.reference_id, reason=f"{type(outcome).__name__}: {outcome}")
                    continue

                results.enhance(
                    reference_id=task.reference_id,
                    content=AnnotationEnhancement(annotations=outcome),
                    supersedes=task.supersedes,
                    derived_from=task.derived_from,
                )
