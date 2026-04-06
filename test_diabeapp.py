import sys
from unittest.mock import MagicMock

# Mock dependencies that are not installed in the environment
sys.modules['streamlit'] = MagicMock()
sys.modules['pandas'] = MagicMock()
sys.modules['requests'] = MagicMock()
sys.modules['plotly'] = MagicMock()
sys.modules['plotly.express'] = MagicMock()
sys.modules['plotly.figure_factory'] = MagicMock()

import unittest
from DiabeApp import clean_bot_response

class TestDiabeApp(unittest.TestCase):
    def test_clean_bot_response_remove_think_tags(self):
        # Test removing <think> tags including multiline
        text = "<think>This is a internal thought\nacross multiple lines</think>Here is the answer."
        expected = "Here is the answer."
        self.assertEqual(clean_bot_response(text), expected)

    def test_clean_bot_response_remove_internal_notes(self):
        # Test removing [notes]
        text = "Hello [some internal note] World [another note]"
        expected = "Hello  World"
        # It replaces with "", leaving double spaces if they were before/after
        # Actually in original code `text = re.sub(r"\[.*?\]", "", text)` it just removes it
        # Let's check exactly how it acts
        self.assertEqual(clean_bot_response(text).strip(), expected.strip())

    def test_clean_bot_response_replace_bullets_and_bold(self):
        text = "• Item 1\n• **Item 2**"
        expected = "- Item 1\n- Item 2"
        self.assertEqual(clean_bot_response(text), expected)

    def test_clean_bot_response_replace_sections(self):
        text = "Resumen Rápido:\nSome content.\nAnálisis Detallado:\nMore content.\nPlan Nutricional:\nDiet plan."
        expected = "## 📌 Resumen:\nSome content.\n## 🔍 Detalles:\nMore content.\n## 🥗 Nutrición:\nDiet plan."
        self.assertEqual(clean_bot_response(text), expected)

    def test_clean_bot_response_combined(self):
        text = "<think>thinking...</think>Resumen Rápido:\n• **Point 1** [internal]\n• Point 2"
        expected = "## 📌 Resumen:\n- Point 1 \n- Point 2"
        self.assertEqual(clean_bot_response(text), expected)

if __name__ == '__main__':
    unittest.main()
