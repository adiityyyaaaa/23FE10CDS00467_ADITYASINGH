"""
Analyst Agent
=============
Performs a deep critical analysis on the Researcher agent's structured
findings — identifying themes, contradictions, evidence gaps, and
the most surprising insight.
"""

import json
import re
import google.generativeai as genai
from pathlib import Path


PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "analyst_prompt.txt"


class AnalystAgent:
    """
    The Analyst agent: the second stage in the multi-agent pipeline.

    Takes the Researcher's JSON output and performs critical analysis:
    themes, contradictions, evidence gaps, and a verdict.
    """

    def __init__(self, model: genai.GenerativeModel, config: dict):
        self.model = model
        self.config = config.get("agents", {}).get("analyst", {})
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def run(self, research_data: dict) -> dict:
        """
        Execute the analyst agent on the researcher's findings.

        Args:
            research_data: The structured dictionary returned by ResearcherAgent.

        Returns:
            A dictionary containing the critical analysis results.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid JSON.
        """
        focus_areas = self.config.get(
            "focus", ["key_themes", "contradictions", "evidence_gaps", "confidence_scores"]
        )

        user_message = (
            f"Here are the research findings to analyze:\n\n"
            f"{json.dumps(research_data, indent=2)}\n\n"
            f"Please analyze these findings focusing on: {', '.join(focus_areas)}.\n"
            f"Return your analysis as the specified JSON structure."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.7,
                max_output_tokens=2048,
            ),
            system_instruction=self.system_prompt,
        )

        raw_text = response.text.strip()
        return self._parse_json(raw_text)

    def stream(self, research_data: dict):
        """
        Stream the analyst agent's response token by token.

        Args:
            research_data: The structured dictionary returned by ResearcherAgent.

        Yields:
            Text chunks as they arrive from the LLM.
        """
        focus_areas = self.config.get(
            "focus", ["key_themes", "contradictions", "evidence_gaps", "confidence_scores"]
        )

        user_message = (
            f"Here are the research findings to analyze:\n\n"
            f"{json.dumps(research_data, indent=2)}\n\n"
            f"Please analyze these findings focusing on: {', '.join(focus_areas)}.\n"
            f"Return your analysis as the specified JSON structure."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.7,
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

        return full_text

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
                f"AnalystAgent returned invalid JSON: {e}\n"
                f"Raw response (first 500 chars): {raw_text[:500]}"
            )
