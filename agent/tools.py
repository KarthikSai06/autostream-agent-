"""Mock lead capture tool for the AutoStream agent."""


def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Simulate sending a qualified lead to the CRM backend.

    Parameters
    ----------
    name     : Full name of the lead.
    email    : Email address of the lead.
    platform : Creator platform (YouTube, Instagram, TikTok, etc.)

    Returns
    -------
    Confirmation string (also printed to console).
    """
    message = f"Lead captured successfully: {name}, {email}, {platform}"
    print(f"\n{'='*50}")
    print(message)
    print(f"{'='*50}\n")
    return message
