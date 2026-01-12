def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Captures lead information.
    
    Args:
        name: Name of the user.
        email: Email of the user.
        platform: Content creation platform (YouTube, Instagram, etc.).
        
    Returns:
        Confirmation message.
    """
    print(f"DEBUG: Executing mock_lead_capture with {name}, {email}, {platform}")
    return f"Lead captured successfully: {name}, {email}, {platform}"
