from ask_agent.primary.prompts import fallback_html


def test_fallback_html_with_citation() -> None:
    html = fallback_html(
        [
            {
                "title": "Offers Guide",
                "url": "https://notion.so/offers",
                "source_type": "notion",
            }
        ],
    )
    assert "I don't know based on the available context." in html
    assert "https://notion.so/offers" in html


def test_fallback_html_without_citation() -> None:
    html = fallback_html([])
    assert html == "<p>I don't know based on the available context.</p>"
