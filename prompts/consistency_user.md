Evaluate consistency between the initial image and the current edited image.

Complete edit-prompt history through the current turn:
{edit_prompt_history}

Return JSON using exactly this structure:
{{
  "consistency_score": 0,
  "preserved_well": ["brief preserved visual element"],
  "unintended_changes": ["brief unintended visual change"],
  "rationale": "one concise sentence explaining the consistency score"
}}
