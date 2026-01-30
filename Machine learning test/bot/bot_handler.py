from __future__ import annotations

import logging
import requests
from typing import Optional

from telegram import Message, Update
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from ml.utils import BLACKLIST, LOG_DIR, ensure_directory

from ml.feature_extraction import extract_text_features, extract_url, extract_url_features
from ml.model_training import load_model, load_all_models
from ml.prediction import (
    combine_features,
    features_to_dataframe,
    predict_label,
    hybrid_predict,
)
from ml.preprocessing import clean_text, extract_domain_from_url

ensure_directory(LOG_DIR)
LOG_FILE = LOG_DIR / "bot.log"

logger = logging.getLogger("phishing_bot")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

TELEGRAM_TOKEN = "7720606196:AAEPdfHVH-P0nFyMwn6XT9XfhirzDUi3nJM"


class PhishingBot:
    """Telegram bot that detects phishing attempts in real-time."""

    def __init__(self) -> None:
        self.model = load_model()  # Keep for backward compatibility
        self.ensemble_models = load_all_models()  # Load ensemble models
        # Dataset matching disabled to prevent prediction crashes
        # self.dataset = load_dataset()

    async def _send_to_backend(self, analysis: dict) -> Optional[str]:
        """
        Send prediction analysis to backend and return explanation ID.
        """
        try:
            response = requests.post("http://127.0.0.1:5000/save", json=analysis, timeout=5)
            if response.status_code == 200:
                data = response.json()
                return data.get("id", None)
            else:
                logger.error("Backend returned non-200 status: %s", response.text)
                return None
        except Exception as exc:
            logger.error("Failed to send to backend: %s", exc)
            return None

    async def start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await update.message.reply_text(
            "Hi! I am a phishing detection bot. "
            "I will check URLs in messages for potential phishing attempts and provide educational feedback."
        )

    async def help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        help_text = (
            "I can help detect potential phishing URLs in your messages. Here's what I do:\n\n"
            "1. Monitor all messages in the chat\n"
            "2. Check URLs and message text for phishing indicators\n"
            "3. Provide educational feedback about why a link might be phishing\n\n"
            "Commands:\n"
            "/start - Start the bot\n"
            "/help - Show this help message\n\n"
            "The bot works automatically - just add it to your group and it will start monitoring messages!"
        )
        await update.message.reply_text(help_text)

    async def handle_message(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Primary handler that inspects every incoming message."""
        try:
            message = update.effective_message
            if not message:
                logger.debug("Ignoring update without message payload: %s", update)
                await self._log_and_fallback(update, context, "", None, None, "no_message_object")
                return

            message_text = self._extract_plain_text(message)
            if not message_text:
                attachment = getattr(message, "effective_attachment", None)
                logger.debug(
                    "Message %s has no textual content (attachment=%s).",
                    message.message_id,
                    attachment,
                )
                await self._log_and_fallback(update, context, "", None, None, "no_text_content")
                return

            if self._is_command(message):
                logger.debug("Skipping command in generic handler: %s", message_text)
                return

            url = extract_url(message_text)

            if not url:
                logger.debug("No URL found in message %s — analyzing text only.", update.message.message_id)
                url_features = {
                    "url_length": 0,
                    "dot_count": 0,
                    "is_shortener": 0,
                    "has_ip": 0,
                    "special_char_count": 0,
                }
                domain = ""
            else:
                domain = extract_domain_from_url(url)

                if domain in BLACKLIST:
                    await self._handle_blacklisted_domain(domain, update, context, message_text, url)
                    return

                url_features = extract_url_features(url)

            text_features = extract_text_features(message_text)
            combined_features = combine_features(url_features, text_features)
            features_df = features_to_dataframe(combined_features)
            features_df = features_df.reindex(sorted(features_df.columns), axis=1)

            # Use hybrid ensemble system if available, otherwise fallback to single model
            if self.ensemble_models:
                prediction_label, confidence, reasons = hybrid_predict(
                    models=self.ensemble_models,
                    features_df=features_df,
                    url=url,
                    text=message_text
                )
            else:
                # Fallback to single model if ensemble not available
                prediction_label, confidence = predict_label(self.model, features_df)
                reasons = []
            self._log_message(update, message_text, prediction_label, confidence, url, "model_inference")

            # Send analysis to backend
            analysis_payload = {
                "message": message_text,
                "url": url,
                "label": prediction_label,
                "confidence": confidence,
                "features": combined_features,
                "heuristics": {},  # if available later
                "reasons": reasons,
                "source": "telegram",
                "chat_id": update.message.chat_id,
                "user": update.message.from_user.username
            }

            explanation_id = await self._send_to_backend(analysis_payload)

            explanation_link = None
            if explanation_id:
                explanation_link = f"http://127.0.0.1:5000/explain?id={explanation_id}"

            if prediction_label == "phishing":
                await self._send_warning(update, context, url, confidence, explanation_link)
            elif prediction_label == "not_phishing":
                await self._send_safe_notice(update, context, url, confidence, explanation_link)
            elif prediction_label is None:
                await self._log_and_fallback(
                    update,
                    context,
                    message_text,
                    prediction_label,
                    confidence,
                    "model_not_available",
                )
        except Exception as exc:  # pragma: no cover
            logger.exception("Unexpected error in handle_message: %s", exc)
            await self._log_and_fallback(update, context, "", None, None, "exception")

    async def _handle_blacklisted_domain(
        self,
        domain: str,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        message_text: str,
        url: str,
    ) -> None:
        chat_type = update.message.chat.type
        logger.info("Blacklisted domain detected: %s", domain)
        self._log_message(update, message_text, "phishing", 100.0, url, "blacklist_match")

        warning = self._build_warning_message(
            chat_type,
            update,
            "This domain is a known URL shortener service, which is often used in phishing attempts.",
            100.0,
            target_type="link",
        )
        await update.message.reply_text(warning)

        if chat_type in ["group", "supergroup"]:
            try:
                await context.bot.send_message(
                    chat_id=update.message.from_user.id,
                    text=(
                        "⚠️ You sent a message containing a potential phishing link. "
                        "Please be careful with sharing suspicious links."
                    ),
                )
            except Exception as exc:  # pragma: no cover
                logger.error("Could not send private warning: %s", exc)

    async def _send_warning(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, url: Optional[str], confidence: Optional[float], explanation_link: Optional[str] = None
    ) -> None:
        chat_type = update.message.chat.type
        reason = "This link shares characteristics with known phishing URLs."
        warning = self._build_warning_message(
            chat_type,
            update,
            reason,
            confidence,
            target_type="link" if url else "message",
        )
        if explanation_link:
            warning += f"\n\n📘 Learn more: {explanation_link}"
        await update.message.reply_text(warning)

        if chat_type in ["group", "supergroup"]:
            try:
                await context.bot.send_message(
                    chat_id=update.message.from_user.id,
                    text=(
                        "⚠️ You sent a message that appears to be a phishing attempt. "
                        "Please be careful with sharing suspicious messages."
                    ),
                )
            except Exception as exc:  # pragma: no cover
                logger.error("Could not send private warning: %s", exc)

    def _build_warning_message(
        self,
        chat_type: str,
        update: Update,
        reason: str,
        confidence: Optional[float],
        *,
        target_type: str,
    ) -> str:
        confidence_display = f"{confidence:.0f}%" if confidence is not None else "unknown"
        detection_line = f"⚠️ This {target_type} is likely phishing ({confidence_display} confidence).\n"

        if chat_type == "private":
            warning = detection_line
        else:
            warning = detection_line
            warning += f"Message from: {update.message.from_user.first_name}\n"
        warning += f"Reason: {reason}"
        return warning

    async def _send_safe_notice(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, url: Optional[str], confidence: Optional[float], explanation_link: Optional[str] = None
    ) -> None:
        chat_type = update.message.chat.type
        phishing_confidence = confidence if confidence is not None else 0.0
        safe_percentage = max(0.0, 100.0 - phishing_confidence)
        confidence_display = f"{safe_percentage:.0f}%"

        if chat_type == "private":
            message = f"✅ This {'link' if url else 'message'} looks safe ({confidence_display} confidence)."
        else:
            message = (
                f"✅ This {'link' if url else 'message'} shared in the group looks safe "
                f"({confidence_display} confidence)."
            )
        if explanation_link:
            message += f"\n\n📘 Learn more: {explanation_link}"
        await update.message.reply_text(message)

    async def _fallback(
        self, update: Update, context: ContextTypes.DEFAULT_TYPE, reason: str = "unmatched"
    ) -> None:
        """Fallback handler invoked when no detection is performed."""
        logger.debug("Fallback triggered (%s) for update_id=%s", reason, update.update_id if update else "n/a")
        if not update or not update.message:
            return

        fallback_map = {
            "no_message_object": "I couldn't read that update. Please try sending the message again.",
            "no_text_content": "I couldn't find any text or links to analyze in that message, but I'm still monitoring.",
            "model_not_available": "My phishing detector isn't available right now. Please try again shortly.",
            "exception": "Something went wrong while analyzing that message. Please try again.",
        }
        reply = fallback_map.get(reason)
        if reply:
            await update.message.reply_text(reply)

    async def _log_and_fallback(
        self,
        update: Update,
        context: ContextTypes.DEFAULT_TYPE,
        message_text: str,
        prediction_label: Optional[str],
        confidence: Optional[float],
        reason: str,
    ) -> None:
        self._log_message(update, message_text, prediction_label, confidence, None, reason)
        await self._fallback(update, context, reason=reason)

    def _log_message(
        self,
        update: Update,
        message_text: str,
        prediction_label: Optional[str],
        confidence: Optional[float],
        url: Optional[str],
        reason: str,
    ) -> None:
        clean_text = (message_text or "").replace("\n", " ").strip()
        if len(clean_text) > 300:
            clean_text = f"{clean_text[:300]}..."
        confidence_str = f"{confidence:.3f}" if confidence is not None else "N/A"
        user = update.message.from_user if update and update.message else None
        logger.info(
            "event=message | reason=%s | chat_id=%s | user=%s | prediction=%s | confidence=%s | url=%s | text=\"%s\"",
            reason,
            update.message.chat_id if update and update.message else "N/A",
            user.username if user else "unknown",
            prediction_label if prediction_label is not None else "N/A",
            confidence_str,
            url or "N/A",
            clean_text,
        )

    def _extract_plain_text(self, message: Message) -> str:
        """Return a normalized textual representation of the message."""
        candidates = [
            message.text,
            message.caption,
            getattr(message, "poll", None) and message.poll.question,
            getattr(message, "game", None) and message.game.description,
        ]
        for candidate in candidates:
            if candidate and candidate.strip():
                return clean_text(candidate)

        attachment = getattr(message, "effective_attachment", None)
        if attachment:
            return clean_text(str(attachment))
        return ""

    @staticmethod
    def _is_command(message: Message) -> bool:
        """Return True when the message is a bot command."""
        if not message.text:
            return False
        text = message.text.strip()
        return text.startswith("/") and (not text.startswith("//"))

    async def unknown_command(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        logger.info("Unknown command received: %s", update.message.text if update.message else "n/a")
        if update.message:
            await update.message.reply_text("I don't recognize that command. Use /help to see available options.")

    async def error_handler(self, update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
        logger.exception("Unhandled exception: %s", context.error)


def run_bot() -> None:
    application = Application.builder().token(TELEGRAM_TOKEN).build()
    bot = PhishingBot()

    application.add_handler(CommandHandler("start", bot.start))
    application.add_handler(CommandHandler("help", bot.help))
    application.add_handler(MessageHandler(filters.COMMAND, bot.unknown_command))
    application.add_handler(MessageHandler(filters.ALL, bot.handle_message))
    application.add_error_handler(bot.error_handler)

    logger.info("Bot is starting...")
    application.run_polling()


__all__ = ["PhishingBot", "run_bot"]

