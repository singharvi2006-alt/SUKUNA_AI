"""
Cookie Policy page for SUKUNA AI.
Describes actual app behavior without inventing legal details.
"""

import streamlit as st


def show_cookie_page():
    """Display the Cookie Policy page."""
    st.title("Cookie Policy")
    st.caption("SUKUNA AI - Smart Academic Journal Recommendation System")

    st.write("""
### Last updated: December 18, 2026

SUKUNA AI does not set tracking cookies, analytics cookies, or advertising cookies.

### 1. Cookies we do not use

This application does not:
- Set first-party tracking cookies
- Set third-party cookies
- Use cookies for analytics or advertising
- Use cookies to identify you across sessions

### 2. Streamlit session cookies

Streamlit, the framework this application is built on, may use session cookies
for its own operation (for example, to maintain your session state while the
app is running). SUKUNA AI does not read, write, or depend on these cookies,
and has no control over them.

### 3. Local storage

SUKUNA AI does not use browser localStorage or sessionStorage for any purpose.
Your search history is stored locally in a SQLite database file
(`data/history.db`) on your machine, not in your browser.

### 4. Your choices

Because this application does not set cookies, there are no cookie preferences
to manage. You may clear your browser's cookies for this site at any time
without affecting SUKUNA AI functionality.

### 5. Contact

Questions about this Cookie Policy may be directed to the repository owner
through the project's GitHub page.

*This policy describes the application's actual behavior. It is not legal
advice and does not create any contractual obligation.*
    """)

    st.divider()
    st.write("© 2026 SUKUNA AI")


def render():
    show_cookie_page()


if __name__ == "__main__":
    show_cookie_page()
