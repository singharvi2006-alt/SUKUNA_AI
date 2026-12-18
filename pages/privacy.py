"""
Privacy Policy page for SUKUNA AI.
Describes actual app behavior without inventing legal details.
"""

import streamlit as st


def show_privacy_page():
    """Display the Privacy Policy page."""
    st.title("Privacy Policy")
    st.caption("SUKUNA AI - Smart Academic Journal Recommendation System")

    st.write("""
### Last updated: December 18, 2026

SUKUNA AI respects your privacy. This Privacy Policy describes what information we handle,
how it is used, and what choices you have when using this application.

### 1. What this application does

SUKUNA AI is a research tool that helps you find relevant academic journals for your work.
It matches your research title, abstract, and keywords against the Directory of Open Access
Journals (DOAJ) metadata using TF-IDF vectorization and cosine similarity.

### 2. Information we do NOT collect

We do not:
- Require you to create an account
- Collect your name, email address, or any personal identifiers
- Track you across websites
- Sell your data to third parties
- Store your research papers or abstracts on any server

### 3. Local data handling

- **Search history**: Your journal search queries and results are stored locally in a SQLite
  database (`data/history.db`) on your machine. This data never leaves your device.
- **Uploaded PDFs**: If you upload a research paper PDF, its text is extracted in memory only
  during the session. The file is not stored on disk and is not transmitted anywhere.
- **Session state**: Navigation and current results are kept in Streamlit session state,
  which is cleared when you close the application.

### 4. External API calls

SUKUNA AI may query the following public APIs when you use external journal lookup features:
- OpenAlex (api.openalex.org)
- Crossref (api.crossref.org)

These calls transmit only your search query (e.g., journal title or ISSN). Your personal
information is not sent. Each service has its own privacy policy governing what it logs.

### 5. Cookies

This application does not set tracking cookies or analytics cookies. Streamlit may use
session cookies for its own operation, but SUKUNA AI does not read or write them.

### 6. Your rights

Since we do not collect personal information, there is no personal data to access,
correct, or delete. You may clear your local search history at any time from the Search
History page, or delete the `data/history.db` file directly.

### 7. Children

This application is not directed at children under 13 and does not knowingly collect
personal information from anyone.

### 8. Contact

If you have questions about this Privacy Policy, contact the repository owner through the
project's GitHub page.

*This policy describes the application's actual behavior. It is not legal advice and does
not create any contractual obligation.*
    """)

    st.divider()
    st.write("© 2026 SUKUNA AI")


def render():
    show_privacy_page()


if __name__ == "__main__":
    show_privacy_page()
