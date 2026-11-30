
"""Streamlit AppTest checks using actual published monitoring reports."""

import httpx
import pytest

from streamlit.testing.v1 import AppTest

from frontend.api_client import (
    APIConnectionError,
    TelecomAPIClient,
)

from frontend.monitoring_reports import (
    load_monitoring_reports,
    SCENARIOS,
)


SCRIPT = """
from frontend.monitoring_dashboard import render_monitoring_dashboard
from frontend.monitoring_reports import load_monitoring_reports
render_monitoring_dashboard(load_monitoring_reports().manifest['model_info'])
"""


EXPECTED_TABS = {
    "Single Customer",
    "Batch Prediction",
    "Risk Analytics",
    "Retention Simulator",
    "Model Monitoring",
}


def assert_clean(at):
    assert not at.exception, [
        x.message for x in at.exception
    ]

    assert not at.error, [
        x.value for x in at.error
    ]


@pytest.fixture
def app():
    at = AppTest.from_string(
        SCRIPT,
        default_timeout=60,
    ).run()

    assert_clean(at)

    return at


@pytest.fixture
def block_http(monkeypatch):
    """Prevent unintended HTTP requests during application tests."""

    def unexpected_request(*args, **kwargs):
        pytest.fail(
            "Unexpected HTTP request during isolated dashboard test"
        )

    monkeypatch.setattr(
        httpx,
        "request",
        unexpected_request,
    )


@pytest.fixture
def mock_online_api(monkeypatch, block_http):
    """Provide deterministic API responses without running services."""

    model_info = dict(
        load_monitoring_reports().manifest["model_info"]
    )

    def get_health(self):
        return {
            "status": "healthy",
            "service": "telecom-churn-api",
            "version": "2.0.0",
        }

    def get_readiness(self):
        return {
            "status": "ready",
            "model_loaded": True,
            "model_alias": model_info["model_alias"],
            "model_version": model_info["model_version"],
        }

    def get_model_info(self):
        return dict(model_info)

    monkeypatch.setattr(
        TelecomAPIClient,
        "get_health",
        get_health,
    )

    monkeypatch.setattr(
        TelecomAPIClient,
        "get_readiness",
        get_readiness,
    )

    monkeypatch.setattr(
        TelecomAPIClient,
        "get_model_info",
        get_model_info,
    )

    return model_info


@pytest.fixture
def mock_offline_api(monkeypatch, block_http):
    """Simulate an unavailable prediction service."""

    def unavailable(self):
        raise APIConnectionError(
            "Unable to connect to the prediction API."
        )

    monkeypatch.setattr(
        TelecomAPIClient,
        "get_health",
        unavailable,
    )

    monkeypatch.setattr(
        TelecomAPIClient,
        "get_readiness",
        unavailable,
    )

    monkeypatch.setattr(
        TelecomAPIClient,
        "get_model_info",
        unavailable,
    )


def section(at, name):
    at.radio(
        key="monitor_section"
    ).set_value(name).run()

    assert_clean(at)

    return at


def metrics(at):
    return {
        m.label: m.value
        for m in at.metric
    }


def test_overview(app):
    assert metrics(app)["Execution"] == "SUCCESS"

    assert (
        metrics(app)["Monitoring health"]
        == "CRITICAL"
    )

    assert metrics(app)["Scenarios"] == "5"

    assert any(
        "match the active model" in x.value
        for x in app.success
    )

    assert len(app.dataframe[0].value) == 5


def test_quality(app):
    section(app, "Data Quality")

    assert [
        m.value
        for m in app.metric
        if m.label == "Rows"
    ] == ["4225", "1409"]

    assert [
        m.value
        for m in app.metric
        if m.label == "Invalid rows"
    ] == ["0", "0"]

    assert len(app.dataframe) == 2


@pytest.mark.parametrize("scenario", SCENARIOS)
@pytest.mark.parametrize(
    "view,rows",
    [
        ("Feature Drift", 23),
        ("Prediction & Target Drift", 4),
        ("Model Performance", 10),
    ],
)
def test_scenario_views(app, scenario, view, rows):
    section(app, view)

    app.selectbox(
        key="monitor_selected_scenario"
    ).set_value(scenario).run()

    assert_clean(app)

    assert len(app.dataframe[0].value) == rows

    if view == "Model Performance":
        expected = (
            load_monitoring_reports()
            .scenario(scenario)["performance"]
            ["current_metrics"]
        )

        assert (
            metrics(app)["ROC AUC"]
            == f"{expected['roc_auc']:.4f}"
        )

        assert (
            metrics(app)["RECALL"]
            == f"{expected['recall']:.4f}"
        )

        assert (
            metrics(app)["F1"]
            == f"{expected['f1']:.4f}"
        )

        assert (
            metrics(app)["BRIER SCORE"]
            == f"{expected['brier_score']:.4f}"
        )

        assert len(app.get("plotly_chart")) >= 1


@pytest.mark.parametrize(
    "statuses,count",
    [
        (["CRITICAL"], 11),
        (["WARNING"], 7),
        (["PASS"], 37),
        ([], 0),
        (["WARNING", "CRITICAL"], 18),
    ],
)
def test_alert_filters(app, statuses, count):
    section(app, "Monitoring Alerts")

    app.multiselect(
        key="monitor_status_filter"
    ).set_value(statuses).run()

    assert_clean(app)

    frame = app.dataframe[0].value

    assert len(frame) == count

    assert set(frame.status).issubset(statuses)

    assert "recommended_action" in frame.columns


def test_alert_scenario_filter(app):
    section(app, "Monitoring Alerts")

    app.multiselect(
        key="monitor_status_filter"
    ).set_value(
        ["PASS", "WARNING", "CRITICAL"]
    ).run()

    app.multiselect(
        key="monitor_scenario_filter"
    ).set_value(["baseline"]).run()

    assert_clean(app)

    assert len(app.dataframe[0].value) == 11

    assert set(
        app.dataframe[0].value.scenario
    ) == {"baseline"}


@pytest.mark.parametrize(
    "suffix",
    ["html", "json", "csv"],
)
def test_report_selection(app, suffix):
    section(app, "Reports")

    name = next(
        n
        for n in load_monitoring_reports().manifest["files"]
        if n.endswith("." + suffix)
    )

    app.selectbox(
        key="monitor_report_file"
    ).set_value(name).run()

    assert_clean(app)

    assert len(app.get("download_button")) == 1


def test_offline_warning():
    at = AppTest.from_string(
        "from frontend.monitoring_dashboard "
        "import render_monitoring_dashboard\n"
        "render_monitoring_dashboard(None)",
        default_timeout=60,
    ).run()

    assert_clean(at)

    assert any(
        "Historical reports" in x.value
        for x in at.warning
    )


def test_missing_reports(monkeypatch):
    import frontend.monitoring_dashboard as dashboard

    def missing():
        raise FileNotFoundError(
            "test missing reports"
        )

    monkeypatch.setattr(
        dashboard,
        "load_monitoring_reports",
        missing,
    )

    at = AppTest.from_string(
        "from frontend.monitoring_dashboard "
        "import render_monitoring_dashboard\n"
        "render_monitoring_dashboard(None)",
        default_timeout=60,
    ).run()

    assert not at.exception

    assert any(
        "unavailable or invalid" in x.value
        for x in at.error
    )


def test_full_app_tabs(mock_online_api):
    """Verify all application tabs with a simulated healthy API."""

    at = AppTest.from_file(
        "app.py",
        default_timeout=90,
    ).run()

    assert_clean(at)

    labels = {
        tab.label
        for tab in at.tabs
    }

    assert EXPECTED_TABS <= labels

    success_messages = [
        element.value
        for element in at.success
    ]

    assert "Prediction API online" in success_messages

    assert "Model ready" in success_messages

    assert any(
        "match the active model" in message
        for message in success_messages
    )


def test_full_app_offline(mock_offline_api):
    """Verify graceful degradation when the API is unavailable."""

    at = AppTest.from_file(
        "app.py",
        default_timeout=90,
    ).run()

    assert not at.exception, [
        x.message for x in at.exception
    ]

    labels = {
        tab.label
        for tab in at.tabs
    }

    assert EXPECTED_TABS <= labels

    error_messages = [
        element.value
        for element in at.error
    ]

    assert error_messages == [
        "Cannot connect to the prediction API. "
        "Check that FastAPI is running."
    ]

    warning_messages = [
        element.value
        for element in at.warning
    ]

    assert any(
        "Prediction service unavailable" in message
        for message in warning_messages
    )

    assert any(
        "Historical reports" in message
        for message in warning_messages
    )

    prediction_buttons = [
        button
        for button in at.button
        if button.label == "Predict Churn Risk"
    ]

    assert len(prediction_buttons) == 1

    assert prediction_buttons[0].disabled

    assert metrics(at)["Execution"] == "SUCCESS"
