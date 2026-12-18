"""
Terms of Service page for SUKUNA AI.
Describes actual app behavior without inventing legal details.
"""

import streamlit as st


def show_terms_page():
    """Display the Terms of Service page."""
    st.title("Terms of Service")
    st.caption("SUKUNA AI - Smart Academic Journal Recommendation System")

    st.write("""
### Last updated: December 18, 2026

These Terms of Service govern your use of SUKUNA AI, a Smart Academic Journal
Recommendation System. By using this application, you agree to these terms.

### 1. About this application

SUKUNA AI helps researchers find relevant academic journals by matching research
titles, abstracts, and keywords against the Directory of Open Access Journals
(DOAJ) metadata using TF-IDF vectorization and cosine similarity.

### 2. Use of the application

You may use SUKUNA AI for academic, research, or personal purposes. You may not
use it for unlawful activities or in a manner that violates the terms of any
external service it queries (such as OpenAlex or Crossref).

### 3. Research paper uploads

If you upload a PDF research paper, you confirm that you have the right to use
that document. Uploaded PDFs are processed in memory only; they are not stored
on our servers (there are no servers — this application runs locally).

### 4. External services

SUKUNA AI may call public APIs including:
- Directory of Open Access Journals (DOAJ)
- OpenAlex (api.openalex.org)
- Crossref (api.crossref.org)

Your use of data from these services is subject to their respective terms of
service and licenses.

### 5. Recommendations are not guarantees

Journal recommendations are based on textual similarity only. A high similarity
score does not guarantee acceptance by any journal, nor does it reflect journal
quality, impact factor, or acceptance probability.

### 6. No warranty

SUKUNA AI is provided "as is" without warranty of any kind. The application and
its recommendations are for informational purposes only.

### 7. Limitation of liability

To the extent permitted by law, the authors and contributors are not liable for
any damages arising from your use of or inability to use this application.

### 8. Changes to these terms

We may update these terms from time to time. Continued use of the application
constitutes acceptance of the current terms.

### 9. Contact

Questions about these Terms of Service may be directed to the repository owner
through the project's GitHub page.

*This document describes the application's actual behavior. It is not legal
advice and does not create any contractual obligation.*
    """)

    st.divider()
    st.write("© 2026 SUKUNA AI")


def render():
    show_terms_page()


if __name__ == "__main__":
    show_terms_page()
