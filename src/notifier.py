"""E-posta (Gmail SMTP) bildirim ve PDF rapor gönderim modülü."""

from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage
from typing import Optional

logger = logging.getLogger(__name__)


class EmailNotifier:
    """Gmail SMTP üzerinden Türkçe HTML özet ve ekli eğitici PDF raporu gönderir."""

    def __init__(
        self,
        smtp_host: str,
        smtp_port: int,
        smtp_user: str,
        smtp_app_password: str,
        email_to: str,
    ) -> None:
        self.smtp_host = (smtp_host or "smtp.gmail.com").strip()
        self.smtp_port = int(smtp_port or 587)
        self.smtp_user = (smtp_user or "").strip()
        self.smtp_app_password = (smtp_app_password or "").strip()
        self.email_to = (email_to or "").strip()

    @property
    def configured(self) -> bool:
        return bool(self.smtp_host and self.smtp_user and self.smtp_app_password and self.email_to)

    def build_message(
        self,
        subject: str,
        html_body: str,
        pdf_bytes: Optional[bytes] = None,
        pdf_filename: Optional[str] = None,
    ) -> EmailMessage:
        """UTF-8 Türkçe HTML gövdeli ve opsiyonel PDF ekli EmailMessage oluşturur."""
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self.smtp_user or self.email_to
        msg["To"] = self.email_to
        msg.set_content(
            "Bu rapor HTML formatındadır. Lütfen HTML destekli bir e-posta istemcisi ile açın.",
            charset="utf-8",
        )
        msg.add_alternative(html_body, subtype="html", charset="utf-8")

        if pdf_bytes is not None:
            filename = pdf_filename or "martin_luk_report.pdf"
            msg.add_attachment(
                pdf_bytes,
                maintype="application",
                subtype="pdf",
                filename=filename,
            )
        return msg

    def send_email(
        self,
        subject: str,
        html_body: str,
        pdf_bytes: Optional[bytes] = None,
        pdf_filename: Optional[str] = None,
    ) -> bool:
        if not self.configured:
            logger.info(
                "E-posta (SMTP) ayarlı değil; gönderim atlandı (Kime: %s, Konu: %s).",
                self.email_to or "tanımsız",
                subject,
            )
            return False
        try:
            msg = self.build_message(subject, html_body, pdf_bytes, pdf_filename)
            with smtplib.SMTP(self.smtp_host, self.smtp_port, timeout=25) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(self.smtp_user, self.smtp_app_password)
                server.send_message(msg)
            logger.info("E-posta başarıyla gönderildi -> %s (%s)", self.email_to, subject)
            return True
        except Exception as exc:
            logger.warning("E-posta gönderimi başarısız (%s): %s", subject, exc)
            return False
