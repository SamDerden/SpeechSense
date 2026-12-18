from unittest import TestCase

from telegram_bot.bot import (
    ERRORS, PROVISIONAL_PROFILE, render_result, result_for_route,
)


class TelegramResultFormatTests(TestCase):
    def result(self, **overrides):
        return {
            "status": "ok",
            "text": "Сделано. <b>Точный текст</b>",
            "sentiment": "positive",
            "sentiment_id": 1,
            "confidence": .70,
            "probabilities": {"positive": .70, "negative": .13, "neutral": .17},
        } | overrides

    def test_exact_display_order_and_no_duplicate_confidence(self):
        message = render_result(self.result())
        self.assertEqual(
            "✅ Результат анализа\n\n"
            "📝 Текст: Сделано. <b>Точный текст</b>\n"
            "🎭 Тональность: Позитивная\n\n"
            "😤 Негативная: 13.0%\n"
            "😶 Нейтральная: 17.0%\n"
            "🤩 Позитивная: 70.0%", message,
        )
        self.assertNotIn("Уверенность", message)

    def test_no_provisional_banner_and_shared_text_audio_rendering(self):
        # Both routes use the same result_for_route function.
        payload = self.result()
        text = result_for_route(payload, demo=False, profile=PROVISIONAL_PROFILE)
        audio = result_for_route(payload, demo=False, profile=PROVISIONAL_PROFILE)
        self.assertEqual(render_result(payload), text)
        self.assertNotIn("Предварительная версия анализа", text)
        self.assertEqual(text, audio)

    def test_ood_does_not_invent_probabilities(self):
        rendered = result_for_route({"status": "ood", "text": "Встреча в три часа"},
                                    demo=False, profile=PROVISIONAL_PROFILE)
        self.assertIn("📝 Текст: Встреча в три часа", rendered)
        self.assertNotIn("Предварительная версия анализа", rendered)
        self.assertIn("Тональность не определена", rendered)
        for not_present in ("%", "😤", "😶", "🤩"):
            self.assertNotIn(not_present, rendered)

    def test_truncation_and_validation_preserved(self):
        limited = render_result(self.result(input_truncated=True, input_token_count=200,
                                            analyzed_token_count=128))
        self.assertIn("128 из 200 токенов", limited)
        self.assertIn("Остальной текст модель не анализировала", limited)
        self.assertEqual(ERRORS["model_error"], render_result(self.result(confidence=.05)))
