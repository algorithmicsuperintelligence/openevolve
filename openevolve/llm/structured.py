"""
Reply types for llm.structured_output

With structured output on, a diff-based iteration asks the model for one of these objects
through the OpenAI SDK's structured outputs instead of SEARCH/REPLACE text. The field
descriptions are part of the JSON schema the model sees, so they carry the instructions.
"""

from typing import List

from pydantic import BaseModel, Field


class CodeEdit(BaseModel):
    """One targeted edit to the current program"""

    search: str = Field(
        description=(
            "Exact lines copied from the current program, including indentation, that occur "
            "exactly once in it. These lines are replaced."
        )
    )
    replace: str = Field(description="The lines that replace `search`.")


class EditReply(BaseModel):
    """A diff-based reply: targeted edits to the current program"""

    explanation: str = Field(description="Your reasoning and what the edits change.")
    edits: List[CodeEdit] = Field(
        description=(
            "Targeted edits to the current program, applied in order. Do not rewrite the "
            "entire program."
        )
    )


class EditReplyWithChangesDescription(EditReply):
    """A diff-based reply that also updates the program's Changes Description"""

    changes_description: str = Field(
        description=(
            "The whole updated Changes Description: the previous one revised to include this "
            "change, not only the new part. Must not be empty. Describe only what your edits "
            "change; if they finish or correct a change an item already claims, rewrite that "
            "item to say what the code now does."
        )
    )
