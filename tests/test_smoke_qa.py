from unittest.mock import Mock

import httpx
import pytest

from scripts.smoke_qa import wait_ready


def test_wait_ready_retries_startup_and_warmup(monkeypatch):
    monkeypatch.setattr("scripts.smoke_qa.time.sleep", lambda seconds: None)
    probe = Mock(side_effect=[
        httpx.RemoteProtocolError("Server starting"),
        httpx.Response(503),
        httpx.Response(200, json={"index_id": "v1"}),
    ])
    with httpx.Client(transport=httpx.MockTransport(probe)) as client:
        assert wait_ready(client, "http://inference/ready") == {"index_id": "v1"}


def test_wait_ready_reports_wrong_endpoint_immediately():
    with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(404))) as client:
        with pytest.raises(httpx.HTTPStatusError):
            wait_ready(client, "http://inference/missing")
