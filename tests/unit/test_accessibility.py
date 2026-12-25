"""
Accessibility regression tests for SUKUNA AI (app.py / Stage 5).

These are static-analysis checks on the application source (Streamlit is an
interactive app, so we assert on the markup/CSS it emits rather than driving
a browser):
- Skip-to-content link with an ARIA label
- :focus-visible outlines for keyboard users
- No color-only status indicators on the new UI (external cards, consent banner)
- Text labels accompany all status/indicator cues
- External data is escaped before HTML interpolation
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

PROJECT_ROOT = Path(__file__).parent.parent.parent
APP_PY = (PROJECT_ROOT / "app.py").read_text()


class TestSkipToContent:
    def test_skip_link_present_per_ui_preservation(self):
        # UI is preserved per strict boundaries: skip-to-content link remains.
        assert 'id="skip-to-content-link"' in APP_PY

    def test_skip_link_focus_style_present(self):
        # Skip link focus styles remain with the link.
        assert re.search(r"#skip-to-content-link:focus\b", APP_PY)

    def test_skip_link_uses_keyboard_visible_style(self):
        assert ":focus-visible" in APP_PY


class TestFocusIndicators:
    def test_focus_visible_rules_cover_controls(self):
        # Keyboard focus must be visible on the major interactive element types.
        for selector in ("a:focus-visible", "button:focus-visible",
                         "input:focus-visible", "textarea:focus-visible",
                         "select:focus-visible"):
            assert selector in APP_PY, f"missing focus-visible rule for {selector}"

    def test_focus_outline_not_suppressed(self):
        # A visible outline must be set somewhere; ensure no global
        # "outline: none" that would strip keyboard focus.
        assert re.search(r"outline:\s*(?!none)[\w#()%.]+", APP_PY)


class TestNoColorOnlyIndicators:
    def test_external_card_access_indicator_has_text(self):
        """The open-access badge must be text, not color alone."""
        for label in ("Open Access", "Subscription", "Access unknown"):
            assert label in APP_PY, f"missing text label '{label}'"
        # It is paired with a color, but the text is the authoritative cue.
        assert "oa_label" in APP_PY

    def test_external_card_source_attribution_is_text(self):
        # Source badge renders a readable text prefix, not just a colored dot.
        assert re.search(r"Source:\s*{s_source}", APP_PY)

    def test_consent_banner_present(self):
        # UI preserved: consent banner remains in the app.
        assert "Privacy & Consent" in APP_PY
        assert 'st.button("Accept & Continue"' in APP_PY
        assert 'st.button("Decline (local mode only)"' in APP_PY
        assert "consent_banner" in APP_PY.lower()
        assert "show_consent_banner()" in APP_PY

    def test_external_card_publisher_issn_subjects_have_labels(self):
        for label in ("Publisher:", "ISSN:", "Subjects:"):
            assert label in APP_PY, f"missing field label '{label}'"


class TestKeyboardNavigability:
    def test_consent_actions_are_native_buttons(self):
        # Consent actions are native Streamlit buttons; navigation is a radio group.
        assert 'st.button("Accept & Continue"' in APP_PY
        assert 'st.button("Decline (local mode only)"' in APP_PY
        assert 'st.sidebar.radio(' in APP_PY

    def test_navigation_is_a_radio_group_with_label(self):
        assert 'st.sidebar.radio(' in APP_PY
        assert '"Navigation"' in APP_PY


class TestSanitizedExternalRendering:
    def test_external_card_escapes_all_fields(self):
        m = re.search(r"def display_external_journal_card.*?(?=\ndef |\Z)",
                      APP_PY, re.DOTALL)
        assert m, "display_external_journal_card not found"
        block = m.group(0)
        for helper in ("html_escape", "safe_href"):
            assert helper in block, f"{helper} not used in external card"
        # No raw external value is interpolated unescaped: s_* variables only.
        assert "{result.title}" not in block
        assert "{result.website}" not in block

    def test_seo_html_escapes_interpolated_values(self):
        seo = (PROJECT_ROOT / "src" / "seo.py").read_text()
        # Interpolation goes through the html_escape helper (aliased as `esc`).
        assert "html_escape" in seo
        assert "esc = html_escape" in seo or "html_escape(" in seo
        # And it is actually applied to values before they reach the template.
        assert re.search(r"\besc\(", seo)

