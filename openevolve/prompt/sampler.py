"""
Prompt sampling for OpenEvolve
"""

import itertools
import logging
import math
import random
from typing import Any, Dict, List, Optional, Tuple, Union

from openevolve.config import PromptConfig
from openevolve.prompt.templates import TemplateManager
from openevolve.utils.format_utils import format_metrics_safe
from openevolve.utils.metrics_utils import (
    fits_in_float,
    format_feature_coordinates,
    get_fitness_score,
    safe_numeric_average,
)

logger = logging.getLogger(__name__)


class PromptSampler:
    """Generates prompts for code evolution"""

    def __init__(self, config: PromptConfig):
        self.config = config
        self.template_manager = TemplateManager(custom_template_dir=config.template_dir)

        # Store custom template mappings
        self.system_template_override = None
        self.user_template_override = None

        # Only log once to reduce duplication
        if not hasattr(logger, "_prompt_sampler_logged"):
            logger.info("Initialized prompt sampler")
            logger._prompt_sampler_logged = True

    def set_templates(
        self, system_template: Optional[str] = None, user_template: Optional[str] = None
    ) -> None:
        """
        Set custom templates to use for this sampler

        Args:
            system_template: Template name for system message
            user_template: Template name for user message
        """
        self.system_template_override = system_template
        self.user_template_override = user_template
        logger.info(f"Set custom templates: system={system_template}, user={user_template}")

    def build_prompt(
        self,
        current_program: str = "",
        parent_program: str = "",
        program_metrics: Dict[str, float] = {},
        previous_programs: List[Dict[str, Any]] = [],
        top_programs: List[Dict[str, Any]] = [],
        inspirations: List[Dict[str, Any]] = [],  # Add inspirations parameter
        language: str = "python",
        evolution_round: int = 0,
        diff_based_evolution: bool = True,
        template_key: Optional[str] = None,
        program_artifacts: Optional[Dict[str, Union[str, bytes]]] = None,
        feature_dimensions: Optional[List[str]] = None,
        current_changes_description: Optional[str] = None,
        island_id: Optional[int] = None,
        lineage_parent_metrics: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """
        Build a prompt for the LLM

        Args:
            current_program: Current program code
            parent_program: Parent program from which current was derived
            program_metrics: Dictionary of metric names to values
            previous_programs: List of previous program attempts
            top_programs: List of top-performing programs (best by fitness)
            inspirations: List of inspiration programs (diverse/creative examples)
            language: Programming language
            evolution_round: Current evolution round
            diff_based_evolution: Whether to use diff-based evolution (True) or full rewrites (False)
            template_key: Optional override for template key
            program_artifacts: Optional artifacts from program evaluation
            island_id: Island receiving the child program
            lineage_parent_metrics: Parent metrics recorded for the last mutation, if available
            **kwargs: Additional keys to replace in the user prompt

        Returns:
            Dictionary with 'system' and 'user' keys
        """
        # Select template based on evolution mode (with overrides)
        if template_key:
            # Use explicitly provided template key
            user_template_key = template_key
        elif self.user_template_override:
            # Use the override set with set_templates
            user_template_key = self.user_template_override
        else:
            # Default behavior: diff-based vs full rewrite
            user_template_key = "diff_user" if diff_based_evolution else "full_rewrite_user"

        # Get the template
        user_template = self.template_manager.get_template(user_template_key)

        # Use system template override if set
        if self.system_template_override:
            system_message = self.template_manager.get_template(self.system_template_override)
        else:
            system_message = self.config.system_message
            if island_id is not None and 0 <= island_id < len(self.config.island_system_messages):
                island_message = self.config.island_system_messages[island_id]
                if island_message is not None:
                    system_message = island_message
            # If system_message is a template name rather than content, get the template
            if system_message in self.template_manager.templates:
                system_message = self.template_manager.get_template(system_message)

        if self.config.programs_as_changes_description:
            if self.config.system_message_changes_description:
                system_message_changes_description = (
                    self.config.system_message_changes_description.strip()
                )
            else:
                system_message_changes_description = self.template_manager.get_template(
                    "system_message_changes_description"
                )

            system_message = self.template_manager.get_template(
                "system_message_with_changes_description"
            ).format(
                system_message=system_message,
                system_message_changes_description=system_message_changes_description,
            )

        # Format metrics
        metrics_str = self._format_metrics(program_metrics)

        # Identify areas for improvement
        improvement_areas = self._identify_improvement_areas(
            current_program, program_metrics, lineage_parent_metrics, feature_dimensions
        )

        # Only the built-in evolution prompts guarantee a separate, complete
        # Current Program section. Custom templates may rely on the history alone.
        can_reference_current = (
            user_template_key in ("diff_user", "full_rewrite_user")
            and not self.config.programs_as_changes_description
            and not (
                self.config.use_template_stochasticity
                and self.config.template_variations.get("current_program")
            )
            and all(
                self.template_manager.is_default(key)
                for key in (user_template_key, "evolution_history", "top_program")
            )
        )
        evolution_history = self._format_evolution_history(
            previous_programs,
            top_programs,
            inspirations,
            language,
            feature_dimensions,
            current_program=current_program if can_reference_current else None,
        )

        # Format artifacts section if enabled and available
        artifacts_section = ""
        if self.config.include_artifacts and program_artifacts:
            artifacts_section = self._render_artifacts(program_artifacts)

        # Apply stochastic template variations if enabled
        if self.config.use_template_stochasticity:
            user_template = self._apply_template_variations(user_template)

        # Calculate fitness and feature coordinates for the new template format
        feature_dimensions = feature_dimensions or []
        fitness_score = get_fitness_score(program_metrics, feature_dimensions)
        feature_coords = format_feature_coordinates(program_metrics, feature_dimensions)

        # Format the final user message
        user_message = user_template.format(
            metrics=metrics_str,
            fitness_score=f"{fitness_score:.4f}",
            feature_coords=feature_coords,
            feature_dimensions=", ".join(feature_dimensions) if feature_dimensions else "None",
            improvement_areas=improvement_areas,
            evolution_history=evolution_history,
            current_program=current_program,
            language=language,
            artifacts=artifacts_section,
            lineage_parent_metrics=lineage_parent_metrics,
            **kwargs,
        )

        if self.config.programs_as_changes_description:
            user_message = self.template_manager.get_template(
                "user_message_with_changes_description"
            ).format(
                user_message=user_message,
                changes_description=current_changes_description.rstrip(),
            )

        return {
            "system": system_message,
            "user": user_message,
        }

    def _format_metrics(self, metrics: Dict[str, float]) -> str:
        """Format metrics for the prompt using safe formatting"""
        # Use safe formatting to handle mixed numeric and string values
        formatted_parts: List[str] = []
        append = formatted_parts.append
        for name, value in metrics.items():
            t = type(value)
            if t is float:
                append(f"- {name}: {value:.4f}")
            elif t is int or (not isinstance(value, bool) and isinstance(value, (int, float))):
                try:
                    append(f"- {name}: {value:.4f}")
                except (ValueError, TypeError, OverflowError):
                    append(f"- {name}: {value}")
            else:
                append(f"- {name}: {value}")
        return "\n".join(formatted_parts)

    def _identify_improvement_areas(
        self,
        current_program: str,
        metrics: Dict[str, float],
        lineage_parent_metrics: Optional[Dict[str, Any]],
        feature_dimensions: Optional[List[str]] = None,
    ) -> str:
        """Identify improvement areas with proper fitness/feature separation"""

        improvement_areas = []
        feature_dimensions = feature_dimensions or []

        if metrics and lineage_parent_metrics:
            current_fitness = get_fitness_score(metrics, feature_dimensions)
            prev_fitness = get_fitness_score(lineage_parent_metrics, feature_dimensions)

            if current_fitness > prev_fitness:
                msg = self.template_manager.get_fragment(
                    "fitness_improved", prev=prev_fitness, current=current_fitness
                )
                improvement_areas.append(msg)
            elif current_fitness < prev_fitness:
                msg = self.template_manager.get_fragment(
                    "fitness_declined", prev=prev_fitness, current=current_fitness
                )
                improvement_areas.append(msg)
            elif abs(current_fitness - prev_fitness) < 1e-6:  # Essentially unchanged
                msg = self.template_manager.get_fragment("fitness_stable", current=current_fitness)
                improvement_areas.append(msg)

        # Note feature exploration (not good/bad, just informational)
        if feature_dimensions:
            feature_coords = format_feature_coordinates(metrics, feature_dimensions)
            if feature_coords == "":
                msg = self.template_manager.get_fragment("no_feature_coordinates")
            else:
                msg = self.template_manager.get_fragment(
                    "exploring_region", features=feature_coords
                )
            improvement_areas.append(msg)

        # Code length check (configurable threshold)
        threshold = (
            self.config.suggest_simplification_after_chars or self.config.code_length_threshold
        )
        if threshold and len(current_program) > threshold:
            msg = self.template_manager.get_fragment("code_too_long", threshold=threshold)
            improvement_areas.append(msg)

        # Default guidance if nothing specific
        if not improvement_areas:
            improvement_areas.append(self.template_manager.get_fragment("no_specific_guidance"))

        return "\n".join(f"- {area}" for area in improvement_areas)

    def _format_evolution_history(
        self,
        previous_programs: List[Dict[str, Any]],
        top_programs: List[Dict[str, Any]],
        inspirations: List[Dict[str, Any]],
        language: str,
        feature_dimensions: Optional[List[str]] = None,
        current_program: Optional[str] = None,
    ) -> str:
        """Format the evolution history for the prompt"""
        # Get templates and loop-invariant fragments once
        tm = self.template_manager
        get_fragment = tm.get_fragment
        history_template = tm.get_template("evolution_history")
        previous_attempt_template = tm.get_template("previous_attempt")
        top_program_template = tm.get_template("top_program")
        current_ref_template = (
            tm.get_template("current_program_reference")
            if current_program
            else top_program_template
        )

        # Format previous attempts (most recent first)
        previous_attempt_parts: List[str] = []
        prev_append = previous_attempt_parts.append
        limit = self.config.num_previous_attempts
        if limit is None:
            limit = 3
        selected_previous = previous_programs[-limit:] if limit else ()
        total_previous = len(previous_programs)

        if selected_previous:
            unknown_changes = get_fragment("attempt_unknown_changes")
            all_improved_frag = get_fragment("attempt_all_metrics_improved")
            all_regressed_frag = get_fragment("attempt_all_metrics_regressed")
            mixed_metrics_frag = get_fragment("attempt_mixed_metrics")
            no_comparable_frag = get_fragment("attempt_no_comparable_metrics")

            for i, program in enumerate(reversed(selected_previous)):
                attempt_number = total_previous - i
                changes = program.get("changes_description")
                if not changes:
                    meta = program.get("metadata")
                    changes = (meta.get("changes") if meta else None) or unknown_changes

                program_metrics = program.get("metrics") or {}

                # Format performance metrics using safe formatting:
                # Booleans are flags, not numeric scores; format as literal 'True' / 'False'
                # rather than floating point numbers (e.g., avoid 'valid: 1.0000').
                performance_parts: List[str] = []
                perf_append = performance_parts.append
                for name, value in program_metrics.items():
                    t = type(value)
                    if t is float:
                        perf_append(f"{name}: {value:.4f}")
                    elif t is bool or isinstance(value, bool):
                        perf_append(f"{name}: {value}")
                    elif t is int or isinstance(value, (int, float)):
                        try:
                            perf_append(f"{name}: {value:.4f}")
                        except (ValueError, TypeError, OverflowError):
                            perf_append(f"{name}: {value}")
                    else:
                        perf_append(f"{name}: {value}")
                performance_str = ", ".join(performance_parts)

                # Determine outcome based on comparison with parent (only numeric metrics)
                meta = program.get("metadata")
                parent_metrics = (meta.get("parent_metrics") if meta else None) or None
                compared = 0
                improved = 0
                regressed = 0
                if parent_metrics:
                    for m, prog_value in program_metrics.items():
                        parent_value = parent_metrics.get(m)
                        if parent_value is None:
                            continue
                        tp = type(prog_value)
                        tq = type(parent_value)
                        if tp is float and tq is float:
                            if math.isnan(prog_value) or math.isnan(parent_value):
                                continue
                            compared += 1
                            if prog_value > parent_value:
                                improved += 1
                            elif prog_value < parent_value:
                                regressed += 1
                        elif (
                            tp is int
                            or (
                                not isinstance(prog_value, bool)
                                and isinstance(prog_value, (int, float))
                            )
                        ) and (
                            tq is int
                            or (
                                not isinstance(parent_value, bool)
                                and isinstance(parent_value, (int, float))
                            )
                        ):
                            try:
                                prog_float = float(prog_value)
                                parent_float = float(parent_value)
                            except (ValueError, TypeError, OverflowError):
                                continue
                            if math.isnan(prog_float) or math.isnan(parent_float):
                                continue
                            compared += 1
                            if prog_float > parent_float:
                                improved += 1
                            elif prog_float < parent_float:
                                regressed += 1

                if compared > 0 and improved == compared:
                    outcome = all_improved_frag
                elif compared > 0 and regressed == compared:
                    outcome = all_regressed_frag
                elif improved > 0:
                    outcome = mixed_metrics_frag
                else:
                    outcome = no_comparable_frag

                prev_append(
                    previous_attempt_template.format(
                        attempt_number=attempt_number,
                        changes=changes,
                        performance=performance_str,
                        outcome=outcome,
                    )
                    + "\n\n"
                )

        # Format top programs and diverse programs
        use_changes = self.config.programs_as_changes_description
        program_language = "text" if use_changes else language
        missing_code = "<missing changes_description>" if use_changes else ""
        feat_dims = feature_dimensions or []
        num_top = self.config.num_top_programs
        selected_top = top_programs[: min(num_top, len(top_programs))]

        top_program_parts: List[str] = []
        if selected_top:
            top_append = top_program_parts.append
            top_metrics_prefix = get_fragment("top_program_metrics_prefix")
            for i, program in enumerate(selected_top):
                program_code = (
                    program.get("changes_description", "")
                    if use_changes
                    else program.get("code", "")
                )
                if not program_code:
                    program_code = missing_code

                metrics = program.get("metrics") or {}
                score = get_fitness_score(metrics, feat_dims)

                key_features = program.get("key_features")
                if not key_features:
                    kf_parts: List[str] = []
                    kf_append = kf_parts.append
                    for name, value in metrics.items():
                        t = type(value)
                        if t is float:
                            kf_append(f"{top_metrics_prefix} {name} ({value:.4f})")
                        elif t is int or (
                            not isinstance(value, bool) and isinstance(value, (int, float))
                        ):
                            try:
                                kf_append(f"{top_metrics_prefix} {name} ({value:.4f})")
                            except (ValueError, TypeError, OverflowError):
                                kf_append(f"{top_metrics_prefix} {name} ({value})")
                        else:
                            kf_append(f"{top_metrics_prefix} {name} ({value})")
                    key_features_str = ", ".join(kf_parts)
                else:
                    key_features_str = ", ".join(key_features)

                tmpl = (
                    current_ref_template
                    if (current_program and program_code == current_program)
                    else top_program_template
                )
                top_append(
                    tmpl.format(
                        program_number=i + 1,
                        score=f"{score:.4f}",
                        language=program_language,
                        program_snippet=program_code,
                        key_features=key_features_str,
                    )
                    + "\n\n"
                )

        # Format diverse programs using num_diverse_programs config
        diverse_parts: List[str] = []
        diverse_programs: List[Dict[str, Any]] = []
        if self.config.num_diverse_programs > 0 and len(top_programs) > num_top:
            # Skip the top programs we already included
            remaining_programs = top_programs[num_top:]
            num_diverse = min(self.config.num_diverse_programs, len(remaining_programs))
            if num_diverse > 0:
                diverse_programs = random.sample(remaining_programs, num_diverse)
                diverse_parts.append("\n\n## " + get_fragment("diverse_programs_title") + "\n\n")
                div_append = diverse_parts.append
                div_metrics_prefix = get_fragment("diverse_program_metrics_prefix")
                for i, program in enumerate(diverse_programs):
                    program_code = (
                        program.get("changes_description", "")
                        if use_changes
                        else program.get("code", "")
                    )
                    if not program_code:
                        program_code = missing_code

                    metrics = program.get("metrics") or {}
                    score = get_fitness_score(metrics, feat_dims)

                    key_features = program.get("key_features")
                    if not key_features:
                        key_features_str = ", ".join(
                            f"{div_metrics_prefix} {name}" for name in itertools.islice(metrics, 2)
                        )
                    else:
                        key_features_str = ", ".join(key_features)

                    tmpl = (
                        current_ref_template
                        if (current_program and program_code == current_program)
                        else top_program_template
                    )
                    div_append(
                        tmpl.format(
                            program_number=f"D{i + 1}",
                            score=f"{score:.4f}",
                            language=program_language,
                            program_snippet=program_code,
                            key_features=key_features_str,
                        )
                        + "\n\n"
                    )

        # Deduplicate: drop inspirations already shown in the top/diverse sections so
        # the same program does not appear twice in the prompt (GitHub issue #452).
        shown_ids = {p.get("id") for p in selected_top if p.get("id") is not None}
        if diverse_programs:
            shown_ids.update(p.get("id") for p in diverse_programs if p.get("id") is not None)
        deduped_inspirations = [
            p for p in inspirations if p.get("id") is None or p.get("id") not in shown_ids
        ]

        # Format inspirations section
        inspirations_section_str = self._format_inspirations_section(
            deduped_inspirations[: self.config.num_inspirations], language, feature_dimensions
        )

        previous_attempts_str = "".join(previous_attempt_parts)
        combined_programs_str = "".join(top_program_parts) + "".join(diverse_parts)

        # Combine into full history
        return history_template.format(
            previous_attempts=previous_attempts_str.strip(),
            top_programs=combined_programs_str.strip(),
            inspirations_section=inspirations_section_str,
        )

    def _format_inspirations_section(
        self,
        inspirations: List[Dict[str, Any]],
        language: str,
        feature_dimensions: Optional[List[str]] = None,
    ) -> str:
        """
        Format the inspirations section for the prompt

        Args:
            inspirations: List of inspiration programs
            language: Programming language

        Returns:
            Formatted inspirations section string
        """
        if not inspirations:
            return ""

        # Get templates
        tm = self.template_manager
        inspirations_section_template = tm.get_template("inspirations_section")
        inspiration_program_template = tm.get_template("inspiration_program")
        use_changes = self.config.programs_as_changes_description
        program_language = "text" if use_changes else language
        missing_code = "<missing changes_description>" if use_changes else ""
        feat_dims = feature_dimensions or []

        inspiration_parts: List[str] = []
        append = inspiration_parts.append

        for i, program in enumerate(inspirations):
            program_code = (
                program.get("changes_description", "") if use_changes else program.get("code", "")
            )
            if not program_code:
                program_code = missing_code

            # Calculate fitness score once and reuse for program type classification
            score = get_fitness_score(program.get("metrics") or {}, feat_dims)
            program_type = self._classify_program_type(program, score)

            # Extract unique features (emphasizing diversity rather than just performance)
            unique_features = self._extract_unique_features(program)

            append(
                inspiration_program_template.format(
                    program_number=i + 1,
                    score=f"{score:.4f}",
                    program_type=program_type,
                    language=program_language,
                    program_snippet=program_code,
                    unique_features=unique_features,
                )
                + "\n\n"
            )

        return inspirations_section_template.format(
            inspiration_programs="".join(inspiration_parts).strip()
        )

    def _classify_program_type(self, program: Dict[str, Any], score: float) -> str:
        """Classify an inspiration program using a precomputed fitness score."""
        metadata = program.get("metadata") or {}
        get_fragment = self.template_manager.get_fragment

        if metadata.get("diverse", False):
            return get_fragment("inspiration_type_diverse")
        if metadata.get("migrant", False):
            return get_fragment("inspiration_type_migrant")
        if metadata.get("random", False):
            return get_fragment("inspiration_type_random")
        if score >= 0.8:
            return get_fragment("inspiration_type_score_high_performer")
        elif score >= 0.6:
            return get_fragment("inspiration_type_score_alternative")
        elif score >= 0.4:
            return get_fragment("inspiration_type_score_experimental")
        else:
            return get_fragment("inspiration_type_score_exploratory")

    def _determine_program_type(
        self, program: Dict[str, Any], feature_dimensions: Optional[List[str]] = None
    ) -> str:
        """
        Determine the type/category of an inspiration program

        Args:
            program: Program dictionary

        Returns:
            String describing the program type
        """
        metadata = program.get("metadata") or {}
        get_fragment = self.template_manager.get_fragment

        # Check metadata for explicit type markers before computing score
        if metadata.get("diverse", False):
            return get_fragment("inspiration_type_diverse")
        if metadata.get("migrant", False):
            return get_fragment("inspiration_type_migrant")
        if metadata.get("random", False):
            return get_fragment("inspiration_type_random")

        score = get_fitness_score(program.get("metrics") or {}, feature_dimensions or [])
        if score >= 0.8:
            return get_fragment("inspiration_type_score_high_performer")
        elif score >= 0.6:
            return get_fragment("inspiration_type_score_alternative")
        elif score >= 0.4:
            return get_fragment("inspiration_type_score_experimental")
        else:
            return get_fragment("inspiration_type_score_exploratory")

    def _extract_unique_features(self, program: Dict[str, Any]) -> str:
        """
        Extract unique features of an inspiration program

        Args:
            program: Program dictionary

        Returns:
            String describing unique aspects of the program
        """
        features: List[str] = []
        append = features.append
        get_fragment = self.template_manager.get_fragment

        # Extract from metadata if available
        metadata = program.get("metadata") or {}
        if "changes" in metadata:
            changes = metadata["changes"]
            if (
                isinstance(changes, str)
                and self.config.include_changes_under_chars
                and len(changes) < self.config.include_changes_under_chars
            ):
                # The features share one line, but a summary has a line for each edit
                joined_changes = " ".join(changes.split())
                append(get_fragment("inspiration_changes_prefix") + f" {joined_changes}")

        # Analyze metrics for standout characteristics
        metrics = program.get("metrics") or {}
        for metric_name, value in metrics.items():
            t = type(value)
            if t is float:
                if not math.isnan(value):
                    if value >= 0.9:
                        append(
                            get_fragment(
                                "inspiration_metrics_excellent",
                                metric_name=metric_name,
                                value=value,
                            )
                        )
                    elif value <= 0.3:
                        append(
                            get_fragment("inspiration_metrics_alternative", metric_name=metric_name)
                        )
            elif fits_in_float(value) and not math.isnan(value):
                if value >= 0.9:
                    append(
                        get_fragment(
                            "inspiration_metrics_excellent", metric_name=metric_name, value=value
                        )
                    )
                elif value <= 0.3:
                    append(get_fragment("inspiration_metrics_alternative", metric_name=metric_name))

        # Code-based features (simple heuristics)
        code = program.get("code", "")
        if code:
            code_lower = code.lower()
            if "class" in code_lower and "def __init__" in code_lower:
                append(get_fragment("inspiration_code_with_class"))
            if "numpy" in code_lower or "np." in code_lower:
                append(get_fragment("inspiration_code_with_numpy"))
            if "for" in code_lower and "while" in code_lower:
                append(get_fragment("inspiration_code_with_mixed_iteration"))
            line_count = code.count("\n") + 1
            concise_max = self.config.concise_implementation_max_lines
            if concise_max and line_count <= concise_max:
                append(get_fragment("inspiration_code_with_concise_line"))
            else:
                comp_min = self.config.comprehensive_implementation_min_lines
                if comp_min and line_count >= comp_min:
                    append(get_fragment("inspiration_code_with_comprehensive_line"))

        # Default if no specific features found
        if not features:
            program_type = self._determine_program_type(program)
            append(f"{program_type} " + get_fragment("inspiration_no_features_postfix"))

        # Use num_top_programs as limit for features (similar to how we limit programs)
        feature_limit = self.config.num_top_programs
        return ", ".join(features[:feature_limit])

    def _apply_template_variations(self, template: str) -> str:
        """Apply stochastic variations to the template"""
        result = template

        # Apply variations defined in the config
        for key, variations in self.config.template_variations.items():
            if variations and f"{{{key}}}" in result:
                chosen_variation = random.choice(variations)
                result = result.replace(f"{{{key}}}", chosen_variation)

        return result

    def _render_artifacts(self, artifacts: Dict[str, Union[str, bytes]]) -> str:
        """
        Render artifacts for prompt inclusion

        Args:
            artifacts: Dictionary of artifact name to content

        Returns:
            Formatted string for prompt inclusion (empty string if no artifacts)
        """
        if not artifacts:
            return ""

        sections = []

        # Process all artifacts using .items()
        for key, value in artifacts.items():
            content = self._safe_decode_artifact(value)
            # Truncate if too long
            if len(content) > self.config.max_artifact_bytes:
                content = content[: self.config.max_artifact_bytes] + "\n... (truncated)"

            sections.append(f"### {key}\n```\n{content}\n```")

        if sections:
            return (
                "## "
                + self.template_manager.get_fragment("artifact_title")
                + "\n\n"
                + "\n\n".join(sections)
            )
        else:
            return ""

    def _safe_decode_artifact(self, value: Union[str, bytes]) -> str:
        """
        Safely decode an artifact value to string

        Args:
            value: Artifact value (string or bytes)

        Returns:
            String representation of the value
        """
        if isinstance(value, str):
            # Apply security filter if enabled
            if self.config.artifact_security_filter:
                return self._apply_security_filter(value)
            return value
        elif isinstance(value, bytes):
            try:
                decoded = value.decode("utf-8", errors="replace")
                if self.config.artifact_security_filter:
                    return self._apply_security_filter(decoded)
                return decoded
            except Exception:
                return f"<binary data: {len(value)} bytes>"
        else:
            return str(value)

    def _apply_security_filter(self, text: str) -> str:
        """
        Apply security filtering to artifact text

        Args:
            text: Input text

        Returns:
            Filtered text with potential secrets/sensitive info removed
        """
        import re

        # Remove ANSI escape sequences
        ansi_escape = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
        filtered = ansi_escape.sub("", text)

        # Redaction patterns for common sensitive values (can be expanded).
        # Named "redaction_patterns" rather than "secret_*" so SAST tools do not
        # misread this redaction table as a hardcoded secret.
        redaction_patterns = [
            (r"\bsk-[A-Za-z0-9_-]{20,}\b", "<REDACTED_API_KEY>"),  # OpenAI-style API keys
            # Require both letters and digits so long compiler identifiers are preserved.
            # Hexadecimal digests such as Git commit SHAs are ordinary diagnostic data.
            (
                r"(?![0-9A-Fa-f]{32,}(?![A-Za-z0-9]))"
                r"(?=[A-Za-z0-9]*[A-Za-z])(?=[A-Za-z0-9]*[0-9])"
                r"[A-Za-z0-9]{32,}",
                "<REDACTED_TOKEN>",
            ),
            (r"password[=:]\s*[^\s]+", "password=<REDACTED>"),  # Password assignments
            # Leave parser diagnostics and short quoted tokens such as
            # "unexpected token: '}'" untouched.
            (
                r"(?<![A-Za-z0-9_])(?<!unexpected )(?<!expected )"
                r"([A-Za-z0-9_-]*token)\s*[=:]\s*"
                r"(?!['\"](?:[^\sA-Za-z0-9]+|[^\s]{1,2})['\"])\S+",
                r"\1=<REDACTED>",
            ),
        ]

        for pattern, replacement in redaction_patterns:
            filtered = re.sub(pattern, replacement, filtered, flags=re.IGNORECASE)

        return filtered
