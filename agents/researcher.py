"""
Researcher Agent
================
Decomposes a research topic into structured sub-questions and
generates comprehensive findings for each using the Gemini LLM.
"""

import json
import re
import google.generativeai as genai
from pathlib import Path


PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "researcher_prompt.txt"


class ResearcherAgent:
    """
    The Researcher agent: the first stage in the multi-agent pipeline.

    Given a topic, it breaks it into focused sub-questions and provides
    detailed findings for each, returning structured JSON output.
    """

    def __init__(self, model: genai.GenerativeModel, config: dict):
        self.model = model
        self.config = config.get("agents", {}).get("researcher", {})
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def run(self, topic: str) -> dict:
        """
        Execute the researcher agent on a given topic.

        Args:
            topic: The research topic as a plain-language string.

        Returns:
            A dictionary containing the structured research findings.

        Raises:
            ValueError: If the LLM response cannot be parsed as valid JSON.
        """
        user_message = (
            f"Research Topic: {topic}\n\n"
            f"Please decompose this topic into {self.config.get('num_subquestions', 6)} "
            f"focused sub-questions and provide {self.config.get('depth', 'comprehensive')} "
            f"findings for each. Return your response as the specified JSON structure."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.75,
                max_output_tokens=2048,
            ),
            system_instruction=self.system_prompt,
        )

        raw_text = response.text.strip()
        return self._parse_json(raw_text, topic)

    def stream(self, topic: str):
        """
        Stream the researcher agent's response token by token.

        Args:
            topic: The research topic.

        Yields:
            Text chunks as they arrive from the LLM.
        """
        user_message = (
            f"Research Topic: {topic}\n\n"
            f"Please decompose this topic into {self.config.get('num_subquestions', 6)} "
            f"focused sub-questions and provide {self.config.get('depth', 'comprehensive')} "
            f"findings for each. Return your response as the specified JSON structure."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.75,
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

    def _parse_json(self, raw_text: str, topic: str) -> dict:
        """
        Extract and parse JSON from the LLM response.

        The model may wrap JSON in markdown code blocks; this method
        strips those before parsing.
        """
        # Strip markdown code fences if present
        cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text, flags=re.MULTILINE)
        cleaned = re.sub(r"\s*```$", "", cleaned, flags=re.MULTILINE)
        cleaned = cleaned.strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"ResearcherAgent returned invalid JSON for topic '{topic}': {e}\n"
                f"Raw response (first 500 chars): {raw_text[:500]}"
            )
