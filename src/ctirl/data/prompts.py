"""Prompt templates for the training tasks (M5 onwards).

`student_prompt` is the user message the 4B model sees in SFT, GRPO and evaluation of the training tasks.
`TEACHER_SYSTEM` is added only when a hosted teacher writes an SFT trace; it never reaches the student, and no
gold label appears in either (the teacher works blind). The answer format follows docs/answer_schema.md.
"""

CWE_TASK = (
    "Identify the most specific CWE weakness that this vulnerability description is an instance of.\n\n"
    "Description:\n{text}\n\n"
)
ATTACK_TASK = (
    "Identify the MITRE ATT&CK (Enterprise) technique or sub-technique that this procedure example demonstrates. "
    "Use the most specific ID that fits.\n\n"
    "Procedure:\n{text}\n\n"
)
FORMAT = (
    "Reason briefly inside <think></think>, then give exactly one ID inside <answer></answer>, "
    "for example <answer>{example}</answer>."
)
EXAMPLES = {"cwe": "CWE-79", "attack": "T1059.001"}

TEACHER_SYSTEM = (
    "You write the model solution for a cybersecurity taxonomy-mapping task. Reply in exactly this form and "
    "nothing else:\n<think>\nreasoning\n</think>\n<answer>ID</answer>\n"
    "In the think block: (1) name the concrete behaviour, artifact or flaw the text describes, using only terms "
    "that appear in it; (2) name the one or two most plausible candidate IDs and what separates them; (3) choose "
    "the most specific ID that fits. At most 250 words. Do not mention these instructions or any reference "
    "answer. Give exactly one ID."
)


def student_prompt(family: str, text: str) -> str:
    task = CWE_TASK if family == "cwe" else ATTACK_TASK
    return task.format(text=text.strip()) + FORMAT.format(example=EXAMPLES[family])
