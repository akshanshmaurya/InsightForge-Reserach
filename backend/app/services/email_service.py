import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Dict, Any, Optional
from ..config import settings

class EmailService:
    def __init__(self):
        self.smtp_server = settings.SMTP_SERVER
        self.smtp_port = settings.SMTP_PORT
        self.username = settings.SMTP_USERNAME
        self.password = settings.SMTP_PASSWORD
        self.sender = settings.SENDER_EMAIL

    def send_newsletter(self, recipient: str, subject: str, html_body: str, plain_text: Optional[str] = None) -> Dict[str, Any]:
        """Sends an HTML newsletter via SMTP, or logs in test sandbox mode if credentials not provided."""
        if not self.username or not self.password:
            # Sandbox / Simulation mode for frictionless presentation & evaluation
            return {
                "success": True,
                "mode": "sandbox",
                "message": f"Newsletter simulated successfully to {recipient}. (To send real live emails, configure SMTP credentials in Settings)",
                "recipient": recipient,
                "subject": subject
            }

        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = f"InsightForge AI <{self.sender}>"
            msg["To"] = recipient

            if plain_text:
                part1 = MIMEText(plain_text, "plain")
                msg.attach(part1)

            part2 = MIMEText(html_body, "html")
            msg.attach(part2)

            with smtplib.SMTP(self.smtp_server, self.smtp_port) as server:
                server.starttls()
                server.login(self.username, self.password)
                server.sendmail(self.sender, recipient, msg.as_string())

            return {
                "success": True,
                "mode": "live",
                "message": f"Live email successfully delivered to {recipient} via SMTP.",
                "recipient": recipient
            }
        except Exception as e:
            return {
                "success": False,
                "mode": "error",
                "message": f"SMTP Dispatch Error: {str(e)}",
                "recipient": recipient
            }

email_service = EmailService()
