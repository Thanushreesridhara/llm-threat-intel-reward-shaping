from ctirl.data.prompts import TEACHER_SYSTEM, student_prompt


def test_prompts_carry_the_text_and_the_format_and_no_label():
    p = student_prompt("cwe", "A buffer overflow in foo.")
    assert "A buffer overflow in foo." in p and "<answer>" in p and "CWE" in p
    q = student_prompt("attack", "Runs powershell.")
    assert "Runs powershell." in q and "ATT&CK" in q and "<think>" in q


def test_teacher_instruction_is_blind():
    assert "gold" not in TEACHER_SYSTEM.lower() and "correct answer" not in TEACHER_SYSTEM.lower()
