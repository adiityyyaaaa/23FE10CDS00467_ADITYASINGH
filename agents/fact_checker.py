"""
Fact-Checker Agent
==================
Reviews the Writer's report, classifies each major claim, assigns
confidence scores, and produces an overall credibility assessment.
"""

import json
import re
import google.generativeai as genai
from pathlib import Path


PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "fact_checker_prompt.txt"


class FactCheckerAgent:
    """
    The Fact-Checker agent: the final stage in the multi-agent pipeline.

    Reads the complete research report and evaluates each major claim
    as SUPPORTED, UNCERTAIN, or UNSUPPORTED with reasoning and suggestions.
    """

    # Emoji badges for display in the UI
    STATUS_BADGE = {
        "SUPPORTED": "✅",
        "UNCERTAIN": "⚠️",
        "UNSUPPORTED": "❌",
    }

    GRADE_COLOR = {
        "A": "#4CAF50",
        "B": "#8BC34A",
        "C": "#FFC107",
        "D": "#F44336",
    }

    def __init__(self, model: genai.GenerativeModel, config: dict):
        self.model = model
        self.config = config.get("agents", {}).get("fact_checker", {})
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def run(self, report_markdown: str) -> dict:
        """
        Execute the fact-checker agent on the written report.

        Args:
            report_markdown: The complete Markdown report from WriterAgent.

        Returns:
            A dictionary containing the fact-checking results, including
            per-claim assessments and an overall credibility score.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid JSON.
        """
        strictness = self.config.get("strictness", "high")
        threshold = self.config.get("confidence_threshold", 0.75)

        user_message = (
            f"Please fact-check the following research report with {strictness} strictness.\n"
            f"Flag any claim with confidence below {threshold} as UNCERTAIN or lower.\n\n"
            f"## REPORT TO FACT-CHECK\n\n"
            f"{report_markdown}\n\n"
            f"Return your assessment as the specified JSON structure."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.5,
                max_output_tokens=2048,
            ),
            system_instruction=self.system_prompt,
        )

        raw_text = response.text.strip()
        return self._parse_json(raw_text)

    def stream(self, report_markdown: str):
        """
        Stream the fact-checker agent's response token by token.

        Args:
            report_markdown: The complete Markdown report from WriterAgent.

        Yields:
            Text chunks as they arrive from the LLM.
        """
        strictness = self.config.get("strictness", "high")
        threshold = self.config.get("confidence_threshold", 0.75)

        user_message = (
            f"Please fact-check the following research report with {strictness} strictness.\n"
            f"Flag any claim with confidence below {threshold} as UNCERTAIN or lower.\n\n"
            f"## REPORT TO FACT-CHECK\n\n"
            f"{report_markdown}\n\n"
            f"Return your assessment as the specified JSON structure."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.5,
                max_output_tokens=2048,
            ),
            system_instruction=self.system_prompt,
            stream=True,
        )

        full_text = ""
        for chunk in response:
            if chunk.text:
                full_text += chunk.text
                yield chunk.text

    def _parse_json(self, raw_text: str) -> dict:
        """
        Extract and parse JSON from the LLM response, stripping any
        markdown code fences the model may have added.
        """
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE)
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"FactCheckerAgent returned invalid JSON: {e}\n"
                f"Raw response (first 500 chars): {raw_text[:500]}"
            )

    def format_claim_badge(self, status: str) -> str:
        """Return the emoji badge for a given claim status."""
        return self.STATUS_BADGE.get(status, "❓")
