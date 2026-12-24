from ctirl.data.prompts import TEACHER_SYSTEM_NATIVE, TEACHER_SYSTEM_NONTHINK, student_prompt


def test_prompts_carry_the_text_and_the_format_and_no_label():
    p = student_prompt("cwe", "A buffer overflow in foo.")
    assert "A buffer overflow in foo." in p and "<answer>" in p and "CWE" in p
    q = student_prompt("attack", "Runs powershell.")
    assert "Runs powershell." in q and "ATT&CK" in q and "<think>" in q


def test_teacher_instructions_are_blind_and_pin_the_versions():
    for text in (TEACHER_SYSTEM_NONTHINK, TEACHER_SYSTEM_NATIVE):
        assert "gold" not in text.lower() and "correct answer" not in text.lower()
        assert "v17.1" in text and "4.17" in text and "Defense Evasion" in text and "Stealth" not in text


def test_d73_wording_asks_for_the_supported_id_and_v1_wording_is_kept():
    from ctirl.data.prompts import ATTACK_TASK, CWE_TASK, V1

    for text in (CWE_TASK, ATTACK_TASK, TEACHER_SYSTEM_NONTHINK, TEACHER_SYSTEM_NATIVE):
        assert "most specific" not in text.replace("more specific", "")
    assert "only if" in CWE_TASK and "only if" in ATTACK_TASK
    assert "most specific" in V1["CWE_TASK"] and "most specific" in V1["TEACHER_SYSTEM_NONTHINK"]
