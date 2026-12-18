"""
Results display components for SUKUNA AI Journal Recommendation System.

Provides components for displaying journal recommendations,
visualizations, and result summaries.
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Optional, Dict, Any
from pathlib import Path

# Import config and utilities
import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from config import THEME, SIMILARITY_LABELS, MIN_SIMILARITY_THRESHOLD
from src.recommender import RecommendationResult, RecommendationConfig
from src.utils import (
    display_journal_card, format_issn, format_subjects,
    truncate_text, export_results_csv, get_theme_colors
)


def display_results_header(results: List[RecommendationResult], query: Dict[str, Any]) -> None:
    """
    Display results header with summary information.

    Args:
        results: List of recommendation results
        query: Query dictionary
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]
    padding_results = [r for r in results if r.journal_title == "No Match"]

    st.subheader(f"Top {len(meaningful_results)} Journal Recommendations")

    # Show query summary
    query_parts = []
    if query.get("title"):
        query_parts.append(f"Title: {truncate_text(query['title'], 50)}")
    if query.get("keywords"):
        query_parts.append(f"Keywords: {', '.join(query['keywords'][:3])}")
    if query.get("subjects"):
        query_parts.append(f"Subjects: {', '.join(query['subjects'][:3])}")

    if query_parts:
        st.caption("Query: " + " | ".join(query_parts))

    # Show padding info if applicable
    if padding_results:
        st.info(padding_results[0].description)


def display_results_cards(results: List[RecommendationResult]) -> None:
    """
    Display journal results as cards.

    Args:
        results: List of recommendation results
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]

    if not meaningful_results:
        st.warning("No meaningful matches found. Try adjusting your input or filters.")
        return

    # Display each result as a card
    for result in meaningful_results:
        display_journal_card(result)


def display_results_table(results: List[RecommendationResult]) -> None:
    """
    Display journal results as a sortable table.

    Args:
        results: List of recommendation results
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]

    if not meaningful_results:
        return

    # Prepare data for table
    table_data = []
    for result in meaningful_results:
        table_data.append({
            "Rank": result.rank,
            "Journal Title": result.journal_title,
            "ISSN": format_issn(result.issn),
            "Publisher": result.publisher or "N/A",
            "Subjects": format_subjects(result.subjects),
            "Similarity": f"{result.similarity_score:.3f}",
            "Open Access": "Yes" if result.open_access else "No",
            "Description": truncate_text(result.description, 100),
            "Website": result.website or "N/A",
        })

    df = pd.DataFrame(table_data)

    # Style the dataframe
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", width="small"),
            "Journal Title": st.column_config.TextColumn("Journal Title", width="large"),
            "ISSN": st.column_config.TextColumn("ISSN", width="medium"),
            "Publisher": st.column_config.TextColumn("Publisher", width="medium"),
            "Subjects": st.column_config.TextColumn("Subjects", width="large"),
            "Similarity": st.column_config.NumberColumn("Similarity", width="small", format="%.3f"),
            "Open Access": st.column_config.TextColumn("Open Access", width="small"),
            "Description": st.column_config.TextColumn("Description", width="large"),
            "Website": st.column_config.LinkColumn("Website", width="small"),
        }
    )


def display_similarity_distribution(results: List[RecommendationResult]) -> None:
    """
    Display similarity score distribution as a bar chart.

    Args:
        results: List of recommendation results
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]

    if not meaningful_results:
        return

    # Create histogram data
    scores = [r.similarity_score for r in meaningful_results]
    titles = [r.journal_title for r in meaningful_results]

    # Create bar chart
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=titles,
        y=scores,
        marker_color=THEME['primary'],
        text=[f"{s:.3f}" for s in scores],
        textposition='auto',
        hovertemplate='<b>%{x}</b><br>Similarity: %{y:.3f}<extra></extra>',
    ))

    fig.update_layout(
        title="Similarity Scores",
        xaxis_title="Journal",
        yaxis_title="Cosine Similarity",
        yaxis=dict(range=[0, 1]),
        template="none",
        paper_bgcolor=THEME['background'],
        plot_bgcolor=THEME['surface'],
        font=dict(color=THEME['text_primary']),
        height=300,
        margin=dict(l=50, r=20, t=50, b=80),
        xaxis=dict(tickangle=-45),
    )

    st.plotly_chart(fig, use_container_width=True)


def display_similarity_histogram(results: List[RecommendationResult]) -> None:
    """
    Display similarity score distribution as a histogram.

    Args:
        results: List of recommendation results
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]

    if not meaningful_results:
        return

    scores = [r.similarity_score for r in meaningful_results]

    fig = go.Figure()

    fig.add_trace(go.Histogram(
        x=scores,
        nbinsx=10,
        marker_color=THEME['primary'],
        opacity=0.8,
        hovertemplate='Range: %{x}<br>Count: %{y}<extra></extra>',
    ))

    fig.update_layout(
        title="Similarity Score Distribution",
        xaxis_title="Cosine Similarity",
        yaxis_title="Number of Journals",
        template="none",
        paper_bgcolor=THEME['background'],
        plot_bgcolor=THEME['surface'],
        font=dict(color=THEME['text_primary']),
        height=300,
        margin=dict(l=50, r=20, t=50, b=50),
    )

    st.plotly_chart(fig, use_container_width=True)


def display_subject_distribution(results: List[RecommendationResult]) -> None:
    """
    Display subject area distribution of recommended journals.

    Args:
        results: List of recommendation results
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]

    if not meaningful_results:
        return

    # Collect all subjects
    all_subjects = []
    for result in meaningful_results:
        if result.subjects:
            if isinstance(result.subjects, list):
                all_subjects.extend([s.strip() for s in result.subjects if s.strip()])
            elif isinstance(result.subjects, str):
                all_subjects.extend([s.strip() for s in result.subjects.split(",") if s.strip()])

    if not all_subjects:
        return

    # Count subjects
    subject_counts = pd.Series(all_subjects).value_counts().head(10)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=subject_counts.values,
        y=subject_counts.index,
        orientation='h',
        marker_color=THEME['primary'],
        text=subject_counts.values,
        textposition='auto',
        hovertemplate='<b>%{y}</b><br>Count: %{x}<extra></extra>',
    ))

    fig.update_layout(
        title="Top Subject Areas",
        xaxis_title="Number of Journals",
        yaxis_title="Subject",
        template="none",
        paper_bgcolor=THEME['background'],
        plot_bgcolor=THEME['surface'],
        font=dict(color=THEME['text_primary']),
        height=300,
        margin=dict(l=120, r=20, t=50, b=50),
    )

    st.plotly_chart(fig, use_container_width=True)


def display_results_visualizations(results: List[RecommendationResult]) -> None:
    """
    Display all result visualizations in tabs.

    Args:
        results: List of recommendation results
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]

    if not meaningful_results:
        return

    tab1, tab2, tab3 = st.tabs(["Score Distribution", "Histogram", "Subject Areas"])

    with tab1:
        display_similarity_distribution(results)

    with tab2:
        display_similarity_histogram(results)

    with tab3:
        display_subject_distribution(results)


def display_results_export(results: List[RecommendationResult], query: Dict[str, Any]) -> None:
    """
    Display export options for results.

    Args:
        results: List of recommendation results
        query: Query dictionary
    """
    meaningful_results = [r for r in results if r.journal_title != "No Match"]

    if not meaningful_results:
        return

    st.markdown("---")
    st.subheader("Export Results")

    col1, col2 = st.columns(2)

    with col1:
        csv_data = export_results_csv(meaningful_results)
        st.download_button(
            label="Download CSV",
            data=csv_data,
            file_name="sukuna_ai_recommendations.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col2:
        # JSON export
        import json
        json_data = json.dumps([
            {
                "rank": r.rank,
                "journal_title": r.journal_title,
                "issn": r.issn,
                "publisher": r.publisher,
                "subjects": r.subjects,
                "similarity_score": r.similarity_score,
                "open_access": r.open_access,
                "description": r.description,
                "website": r.website,
            }
            for r in meaningful_results
        ], indent=2)

        st.download_button(
            label="Download JSON",
            data=json_data,
            file_name="sukuna_ai_recommendations.json",
            mime="application/json",
            use_container_width=True,
        )


def display_no_results_message(query: Dict[str, Any]) -> None:
    """
    Display helpful message when no results are found.

    Args:
        query: Query dictionary
    """
    st.warning("No journal recommendations found for your query.")

    st.markdown("""
    **Suggestions to improve results:**
    - Try broader or different keywords
    - Remove subject filters to search all journals
    - Provide a more detailed abstract
    - Check if the DOAJ dataset is loaded correctly
    """)

    if query:
        st.caption("Previous query: " + " | ".join(
            f"{k}: {v}" for k, v in query.items() if v
        ))


def display_recommendation_results(
    results: List[RecommendationResult],
    query: Dict[str, Any],
    config: Optional[RecommendationConfig] = None,
    show_visualizations: bool = True,
    show_table: bool = False,
    show_export: bool = True,
) -> None:
    """
    Main function to display complete recommendation results.

    Args:
        results: List of recommendation results
        query: Query dictionary
        config: Optional recommendation configuration
        show_visualizations: Whether to show visualizations
        show_table: Whether to show table view
        show_export: Whether to show export options
    """
    if not results:
        display_no_results_message(query)
        return

    # Header
    display_results_header(results, query)

    # Card view (default)
    display_results_cards(results)

    # Table view if requested
    if show_table:
        st.markdown("---")
        st.subheader("Table View")
        display_results_table(results)

    # Visualizations
    if show_visualizations:
        st.markdown("---")
        display_results_visualizations(results)

    # Export options
    if show_export:
        display_results_export(results, query)


def display_history_results(entries: List[Dict[str, Any]]) -> None:
    """
    Display search history entries.

    Args:
        entries: List of history entry dictionaries
    """
    if not entries:
        st.info("No search history available.")
        return

    st.markdown(f"**{len(entries)} previous searches**")

    for entry in entries:
        with st.expander(
            f"#{entry.get('id', 'N/A')} - {format_time_ago(entry.get('timestamp', ''))}",
            expanded=False,
        ):
            # Query info
            col1, col2 = st.columns([2, 1])

            with col1:
                query = entry.get("query", {})
                if query:
                    query_parts = []
                    if query.get("title"):
                        query_parts.append(f"Title: {truncate_text(query['title'], 60)}")
                    if query.get("abstract"):
                        abstract_preview = truncate_text(query['abstract'], 80)
                        query_parts.append(f"Abstract: {abstract_preview}")
                    if query.get("keywords"):
                        query_parts.append(f"Keywords: {', '.join(query['keywords'][:5])}")

                    if query_parts:
                        st.markdown("**Query:**")
                        st.caption(" | ".join(query_parts))

            with col2:
                st.markdown(f"**Results:** {entry.get('actual_results_count', 0)} journals")
                st.markdown(f"**Time:** {entry.get('formatted_time', 'Unknown')}")

            # Result summaries
            results = entry.get("results", [])
            if results:
                st.markdown("**Recommended Journals:**")
                for r in results[:5]:  # Show top 5
                    st.caption(f"{r['rank']}. {r['journal_title']} "
                              f"(Similarity: {r.get('similarity_score', 0):.2f})")
            else:
                st.caption("No results stored for this entry")

            # Action buttons
            col_a, col_b = st.columns(2)
            with col_a:
                if st.button("Re-run Query", key=f"re-run-{entry.get('id', 'unknown')}"):
                    st.session_state.current_query = query
                    st.rerun()

            with col_b:
                if st.button("Delete", key=f"del-{entry.get('id', 'unknown')}"):
                    from src.services.history_service import get_history_service
                    history_service = get_history_service()
                    history_service.delete_entry(entry.get('id'))
                    st.rerun()


# Legacy function for backward compatibility
def show_results(
    results: List[RecommendationResult],
    query: Dict[str, Any] = None,
) -> None:
    """
    Legacy function to display results.

    Args:
        results: List of recommendation results
        query: Optional query dictionary
    """
    if query is None:
        query = {}

    display_recommendation_results(results, query)