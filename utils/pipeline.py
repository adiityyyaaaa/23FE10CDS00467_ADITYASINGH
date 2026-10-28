"""
Pipeline Orchestrator
=====================
Coordinates the four agents in sequence, passing each agent's output
as input to the next. Supports both synchronous and streaming modes.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import google.generativeai as genai
import yaml

from agents import ResearcherAgent, AnalystAgent, WriterAgent, FactCheckerAgent


@dataclass
class PipelineResult:
    """Container for the full pipeline output."""
    topic: str
    research_data: dict = field(default_factory=dict)
    analysis_data: dict = field(default_factory=dict)
    report_markdown: str = ""
    fact_check_data: dict = field(default_factory=dict)
    elapsed_times: dict = field(default_factory=dict)
    success: bool = False
    error: Optional[str] = None


class ResearchPipeline:
    """
    Orchestrates the full 4-agent research pipeline:
    Researcher → Analyst → Writer → Fact-Checker.

    Usage:
        pipeline = ResearchPipeline(config)
        result = pipeline.run("The impact of AI on employment")
    """

    STAGES = ["researcher", "analyst", "writer", "fact_checker"]

    def __init__(self, config: dict):
        self.config = config
        self._init_gemini()
        self._init_agents()

    def _init_gemini(self):
        """Configure the Gemini client from environment variables."""
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY not found. Please set it in your .env file."
            )
        genai.configure(api_key=api_key)

        gemini_cfg = self.config.get("gemini", {})
        self.model = genai.GenerativeModel(
            model_name=gemini_cfg.get("model", "gemini-1.5-flash"),
        )

    def _init_agents(self):
        """Instantiate all four agents with the shared model and config."""
        self.researcher = ResearcherAgent(self.model, self.config)
        self.analyst = AnalystAgent(self.model, self.config)
        self.writer = WriterAgent(self.model, self.config)
        self.fact_checker = FactCheckerAgent(self.model, self.config)

    def run(
        self,
        topic: str,
        on_stage_start: Optional[Callable[[str], None]] = None,
        on_stage_end: Optional[Callable[[str, float], None]] = None,
    ) -> PipelineResult:
        """
        Run the full research pipeline synchronously.

        Args:
            topic: The research topic.
            on_stage_start: Optional callback invoked when a stage begins.
            on_stage_end: Optional callback invoked when a stage ends (name, elapsed).

        Returns:
            A PipelineResult containing all agent outputs.
        """
        result = PipelineResult(topic=topic)

        try:
            # Stage 1: Researcher
            if on_stage_start:
                on_stage_start("researcher")
            t0 = time.time()
            result.research_data = self.researcher.run(topic)
            elapsed = time.time() - t0
            result.elapsed_times["researcher"] = elapsed
            if on_stage_end:
                on_stage_end("researcher", elapsed)

            # Stage 2: Analyst
            if on_stage_start:
                on_stage_start("analyst")
            t0 = time.time()
            result.analysis_data = self.analyst.run(result.research_data)
            elapsed = time.time() - t0
            result.elapsed_times["analyst"] = elapsed
            if on_stage_end:
                on_stage_end("analyst", elapsed)

            # Stage 3: Writer
            if on_stage_start:
                on_stage_start("writer")
            t0 = time.time()
            result.report_markdown = self.writer.run(
                result.research_data, result.analysis_data
            )
            elapsed = time.time() - t0
            result.elapsed_times["writer"] = elapsed
            if on_stage_end:
                on_stage_end("writer", elapsed)

            # Stage 4: Fact-Checker
            if on_stage_start:
                on_stage_start("fact_checker")
            t0 = time.time()
            result.fact_check_data = self.fact_checker.run(result.report_markdown)
            elapsed = time.time() - t0
            result.elapsed_times["fact_checker"] = elapsed
            if on_stage_end:
                on_stage_end("fact_checker", elapsed)

            result.success = True

        except Exception as e:
            result.error = str(e)
            result.success = False

        return result


def load_config(config_path: str = "config.yaml") -> dict:
    """Load the YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
