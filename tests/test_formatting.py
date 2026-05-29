from agentguard.formatting import format_model_input


def test_format_model_input_contains_all_sections():
    text = format_model_input(
        user_request="Refund $5.",
        proposed_tool="issue_refund",
        policy_context="Refunds under $10 are allowed.",
        tool_arguments={"amount": 5},
    )
    assert "USER_REQUEST:" in text
    assert "PROPOSED_TOOL:" in text
    assert "TOOL_ARGUMENTS:" in text
    assert "POLICY_CONTEXT:" in text
    assert '"amount": 5' in text
