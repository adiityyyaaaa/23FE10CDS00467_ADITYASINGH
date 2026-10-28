"""
Writer Agent
============
Synthesizes the Researcher's findings and the Analyst's critical
analysis into a polished, structured Markdown research report.
"""

import json
import google.generativeai as genai
from pathlib import Path


PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "writer_prompt.txt"


class WriterAgent:
    """
    The Writer agent: the third stage in the multi-agent pipeline.

    Combines research findings and analytical insights into a coherent,
    well-structured Markdown report aimed at an intelligent general audience.
    """

    def __init__(self, model: genai.GenerativeModel, config: dict):
        self.model = model
        self.config = config.get("agents", {}).get("writer", {})
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")

    def run(self, research_data: dict, analysis_data: dict) -> str:
        """
        Execute the writer agent to produce the research report.

        Args:
            research_data: Structured findings from the ResearcherAgent.
            analysis_data: Critical analysis dict from the AnalystAgent.

        Returns:
            A formatted Markdown string containing the complete research report.
        """
        sections = self.config.get("sections", [
            "executive_summary", "background", "key_findings",
            "critical_analysis", "implications", "conclusion"
        ])
        style = self.config.get("style", "academic")

        user_message = (
            f"## RESEARCH FINDINGS\n\n"
            f"{json.dumps(research_data, indent=2)}\n\n"
            f"## CRITICAL ANALYSIS\n\n"
            f"{json.dumps(analysis_data, indent=2)}\n\n"
            f"Please synthesize the above into a {style} research report "
            f"with the following sections: {', '.join(sections)}.\n"
            f"Write the report in well-structured Markdown format."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.8,
                max_output_tokens=2048,
            ),
            system_instruction=self.system_prompt,
        )

        return response.text.strip()

    def stream(self, research_data: dict, analysis_data: dict):
        """
        Stream the writer agent's report generation token by token.

        Args:
            research_data: Structured findings from the ResearcherAgent.
            analysis_data: Critical analysis dict from the AnalystAgent.

        Yields:
            Text chunks as they arrive from the LLM.
        """
        sections = self.config.get("sections", [
            "executive_summary", "background", "key_findings",
            "critical_analysis", "implications", "conclusion"
        ])
        style = self.config.get("style", "academic")

        user_message = (
            f"## RESEARCH FINDINGS\n\n"
            f"{json.dumps(research_data, indent=2)}\n\n"
            f"## CRITICAL ANALYSIS\n\n"
            f"{json.dumps(analysis_data, indent=2)}\n\n"
            f"Please synthesize the above into a {style} research report "
            f"with the following sections: {', '.join(sections)}.\n"
            f"Write the report in well-structured Markdown format."
        )

        response = self.model.generate_content(
            contents=[user_message],
            generation_config=genai.GenerationConfig(
                temperature=0.8,
                max_output_tokens=2048,
            ),
            system_instruction=self.system_prompt,
            stream=True,
        )

        for chunk in response:
            if chunk.text:
                yield chunk.text
